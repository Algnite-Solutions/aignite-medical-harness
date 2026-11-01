"""Experimental NIfTI -> 2D slices -> one unit vector per sequence volume.

This is not a native 3D encoder, multi-sequence fusion, or an AMA tool. No mask,
diagnosis, patient identity, or report enters the encoding calculation.
"""

import io
import json
import math

import numpy as np
from PIL import Image

from .encoder import DIMENSION, batch_signature, encode_batches

PROTOCOL = {
    "name": "liver_mri_uniform_slices_v1", "version": 1,
    "canonical": "nibabel.as_closest_canonical RAS axis reorder; no oblique resampling",
    "normalization": "finite nonzero volume voxels percentile 1/99, clipped uint8",
    "selection": "up to 16 evenly spaced nonempty slices along canonical third axis; no ROI",
    "render": "grayscale RGB, physical in-plane aspect ratio, bilinear fit and black pad to 448x448",
    "aggregation": "FP32 mean of L2-normalized slice embeddings, then L2 normalize",
    "input_variant": "original_only", "scope": "internal_exploration_not_eval_safe",
}


def volume_signature(encoder_signature):
    """Never use a slice/image collection for aggregated volume vectors."""
    return json.dumps({
        "encoder": json.loads(encoder_signature), "mri_preprocessing": PROTOCOL,
    }, sort_keys=True)


def render_volume(path, *, max_bytes=512 * 1024**2):
    """Read a 3D NIfTI and return PNG bytes plus reproducible geometry metadata.

    max_bytes bounds the float32 voxel array, not total peak process memory:
    canonicalization, masks and percentile calculation require extra space.
    RAS axis reordering preserves obliquity; it is not anatomical resampling.
    """
    import nibabel as nib

    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    source = nib.load(str(path))
    if len(source.shape) != 3 or min(source.shape) <= 0:
        raise ValueError("Only nonempty explicit 3D volumes supported")
    if math.prod(source.shape) * 4 > max_bytes:
        raise ValueError("Volume exceeds float32 memory bound")
    if int(source.header["qform_code"]) == 0 and int(source.header["sform_code"]) == 0:
        raise ValueError("Missing trusted spatial transform")
    image = nib.as_closest_canonical(source)
    data = image.get_fdata(dtype=np.float32)
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Invalid voxel spacing")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite voxels")
    foreground = data != 0
    values = data[foreground]
    if values.size == 0:
        raise ValueError("Empty volume")
    low, high = np.percentile(values, [1, 99])
    if not high > low:
        raise ValueError("Constant intensity volume")

    threshold = max(1, int(data.shape[0] * data.shape[1] * .01))
    active = np.flatnonzero(foreground.sum(axis=(0, 1)) >= threshold)
    if len(active) == 0:
        raise ValueError("No nonempty planes")
    positions = np.rint(np.linspace(0, len(active) - 1, min(16, len(active)))).astype(int)
    selected = active[np.unique(positions)]
    output = []
    for z in selected:
        plane = np.clip((data[:, :, z] - low) / (high - low), 0, 1)
        plane[~foreground[:, :, z]] = 0
        pixels = np.rint(plane.T * 255).astype(np.uint8)
        rendered = Image.fromarray(pixels).convert("RGB")
        width, height = data.shape[0] * spacing[0], data.shape[1] * spacing[1]
        scale = 448 / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rendered = rendered.resize(size, Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (448, 448))
        canvas.paste(rendered, ((448 - size[0]) // 2, (448 - size[1]) // 2))
        stream = io.BytesIO()
        canvas.save(stream, format="PNG")
        output.append(stream.getvalue())
    return output, {
        "canonical_shape": list(data.shape), "spacing": spacing.tolist(),
        "slice_indices": [int(z) for z in selected],
        "orientation": list(nib.aff2axcodes(image.affine)),
        "intensity_percentiles": [float(low), float(high)],
    }


def aggregate(vectors):
    """v_volume = normalize(mean(normalize(v_slice))), using FP32."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != DIMENSION or not len(vectors):
        raise ValueError("Invalid slice embedding shape")
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite slice embeddings")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Slice embeddings must already be L2 normalized")
    average = vectors.mean(axis=0)
    norm = np.linalg.norm(average)
    if norm < 1e-8:
        raise ValueError("Degenerate volume mean")
    return average / norm


def encode_volume(encoder, path):
    """Reuse the caller's encoder; batch the slices, not unrelated volumes."""
    # Validate before reading a potentially large volume.
    batch_signature(encoder.batch_size)
    images, geometry = render_volume(path)
    batches = list(encode_batches(encoder, (io.BytesIO(data) for data in images)))
    vector = aggregate(np.concatenate(batches, axis=0))
    return vector, {
        "signature": json.loads(volume_signature(encoder.signature)),
        "slice_count": len(images), "geometry": geometry,
    }
