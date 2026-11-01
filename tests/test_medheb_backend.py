"""Synthetic CPU checks for optional server examples; never contact the DGX."""

import io
import json

import pytest

np = pytest.importorskip("numpy")
nib = pytest.importorskip("nibabel")
from PIL import Image

from examples.medheb_backend.encoder import GPUEncoder, batch_signature, encode_batches
from examples.medheb_backend.mri import aggregate, encode_volume, render_volume, volume_signature


def save_volume(tmp_path, data=None, affine=None):
    if data is None:
        data = np.arange(20 * 24 * 30, dtype=np.float32).reshape(20, 24, 30) + 1
    if affine is None:
        affine = np.diag([1., 2., 3., 1.])
    path = tmp_path / "synthetic.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


@pytest.mark.parametrize("size", [0, 3, 32, True, "16"])
def test_invalid_batch_size(size):
    with pytest.raises(ValueError):
        batch_signature(size)


def test_protocol_namespace_includes_batch_revision_and_volume_aggregation():
    image = batch_signature()
    assert json.loads(image)["batch_size"] == 2
    assert image != batch_signature(16)
    assert image != batch_signature(revision="different-checkpoint")
    assert volume_signature(image) != image
    assert volume_signature(image) != volume_signature(batch_signature(16))


def test_tail_padding_repeats_last_image_without_reordering():
    encoder = GPUEncoder.__new__(GPUEncoder)
    encoder.batch_size = 16
    encoder.processor = lambda images, **_: {"pixel_values": np.stack([np.asarray(im) for im in images])}
    inputs = []
    for value in range(3):
        stream = io.BytesIO()
        Image.new("L", (5, 7), value).save(stream, format="PNG")
        stream.seek(0)
        inputs.append(stream)
    pixels, count = encoder.prepare_batch(inputs)
    assert count == 3
    assert pixels.shape == (16, 7, 5, 3)
    assert pixels[:3, 0, 0, 0].tolist() == [0, 1, 2]
    assert (pixels[3:] == 2).all()
    with pytest.raises(ValueError):
        encoder.prepare_batch([])
    with pytest.raises(ValueError):
        encoder.prepare_batch([None] * 17)


def test_batch_iterator_is_bounded_ordered_and_propagates_failure():
    consumed = []
    calls = []

    def inputs():
        for i in range(35):
            consumed.append(i)
            yield i

    class Encoder:
        batch_size = 16

        def encode_batch(self, batch):
            calls.append(len(batch))
            return np.asarray(batch)

    batches = encode_batches(Encoder(), inputs())
    assert consumed == []
    assert next(batches).tolist() == list(range(16))
    assert len(consumed) == 16
    assert np.concatenate(list(batches)).tolist() == list(range(16, 35))
    assert calls == [16, 16, 3]

    class Broken(Encoder):
        def encode_batch(self, batch):
            raise RuntimeError("encoding failed")

    with pytest.raises(RuntimeError, match="encoding failed"):
        list(encode_batches(Broken(), range(2)))


def test_slices_are_canonical_with_physical_aspect_ratio(tmp_path):
    path = save_volume(tmp_path, affine=np.diag([-1., 2., 3., 1.]))
    images, metadata = render_volume(path)
    assert len(images) == 16
    assert metadata["orientation"] == ["R", "A", "S"]
    assert metadata["slice_indices"][0] == 0
    assert metadata["slice_indices"][-1] == 29
    assert len(set(metadata["slice_indices"])) == 16
    with Image.open(io.BytesIO(images[0])) as image:
        assert image.mode == "RGB" and image.size == (448, 448)
        pixels = np.asarray(image)
        # Physical width 20, height 48 -> width 187 with horizontal black padding.
        assert not pixels[:, :130].any()
        assert not pixels[:, 317:].any()


@pytest.mark.parametrize("data", [
    np.ones((3, 4, 5, 2), np.float32),
    np.ones((3, 4, 5), np.float32),
    np.zeros((3, 4, 5), np.float32),
    np.full((3, 4, 5), np.nan, np.float32),
])
def test_invalid_volumes_are_rejected(tmp_path, data):
    with pytest.raises(ValueError):
        render_volume(save_volume(tmp_path, data=data))


def test_voxel_memory_bound_and_missing_transform(tmp_path):
    path = save_volume(tmp_path)
    with pytest.raises(ValueError, match="memory bound"):
        render_volume(path, max_bytes=16)
    image = nib.load(path)
    image.set_qform(None, code=0)
    image.set_sform(None, code=0)
    nib.save(image, path)
    with pytest.raises(ValueError, match="spatial transform"):
        render_volume(path)


def test_short_volume_has_no_duplicate_slices(tmp_path):
    data = np.arange(4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3) + 1
    images, metadata = render_volume(save_volume(tmp_path, data=data))
    assert len(images) == 3
    assert metadata["slice_indices"] == [0, 1, 2]


def test_aggregation_uses_equal_slice_weights_and_rejects_degenerate_vectors():
    vectors = np.zeros((3, 1152), np.float32)
    vectors[0, 0] = vectors[2, 0] = vectors[1, 1] = 1
    expected = np.zeros(1152, np.float32)
    expected[:2] = [2 / np.sqrt(5), 1 / np.sqrt(5)]
    np.testing.assert_allclose(aggregate(vectors), expected, atol=1e-7)
    with pytest.raises(ValueError, match="normalized"):
        aggregate(vectors * 2)
    with pytest.raises(ValueError, match="Degenerate"):
        aggregate(np.stack([vectors[0], -vectors[0]]))
    with pytest.raises(ValueError, match="Nonfinite"):
        aggregate(np.full((1, 1152), np.nan))


def test_volume_pipeline_batches_slices_and_preserves_protocol(tmp_path):
    class Encoder:
        batch_size = 4
        signature = batch_signature(4)

        def __init__(self):
            self.calls = []

        def encode_batch(self, images):
            self.calls.append(len(images))
            for stream in images:
                with Image.open(stream) as image:
                    assert image.size == (448, 448)
            vectors = np.zeros((len(images), 1152), np.float32)
            vectors[:, 0] = 1
            return vectors

    encoder = Encoder()
    vector, meta = encode_volume(encoder, save_volume(tmp_path))
    assert encoder.calls == [4, 4, 4, 4]
    assert vector.shape == (1152,) and vector[0] == 1
    assert meta["slice_count"] == 16
    assert meta["signature"]["encoder"]["batch_size"] == 4
    assert meta["signature"]["mri_preprocessing"]["scope"] == "internal_exploration_not_eval_safe"
