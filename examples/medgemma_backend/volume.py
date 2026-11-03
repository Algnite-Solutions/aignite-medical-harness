"""NIfTI-only MRI adaptation of Google's ordered slice/image prompting.

MRI percentile normalization is our design choice, not Google's CT windowing.
"""
import hashlib
from pathlib import Path
import numpy as np
import nibabel as nib
from PIL import Image
from ama.medgemma_mri.schema import Entry

MAX_BYTES = 256 * 1024 * 1024
MAX_VOXELS = 32_000_000

def prepare(root: Path, entry: Entry, count: int):
    root = root.resolve()
    relative = Path(entry.path)
    path = (root / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root):
        raise ValueError('unsafe_manifest_path')
    if not path.name.endswith(('.nii', '.nii.gz')) or path.stat().st_size > MAX_BYTES:
        raise ValueError('unsupported_or_oversized_file')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != entry.sha256:
        raise ValueError('volume_digest_mismatch')
    original = nib.load(path)
    if len(original.shape) != 3 or np.prod(original.shape, dtype=np.int64) > MAX_VOXELS:
        raise ValueError('volume_shape_limit')
    if not np.isfinite(original.affine).all() or abs(np.linalg.det(original.affine[:3,:3])) < 1e-10:
        raise ValueError('invalid_geometry')
    volume = nib.as_closest_canonical(original)
    data = volume.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError('nonfinite_volume')
    low, high = np.percentile(data, [1,99])
    if high <= low:
        raise ValueError('constant_volume')
    indices = np.linspace(0, data.shape[2]-1, min(count, data.shape[2])).round().astype(int).tolist()
    images = []
    for i in indices:
        pixels = np.clip((data[:,:,i]-low)/(high-low), 0, 1)
        images.append(Image.fromarray(np.round(pixels.T[::-1]*255).astype('uint8')).convert('RGB'))
    return images, dict(volume_sha256=digest, original_shape=list(original.shape),
        canonical_shape=list(data.shape), indices=indices,
        positions_ras_mm=[nib.affines.apply_affine(volume.affine, [0,0,i]).tolist() for i in indices],
        normalization_bounds=[float(low),float(high)])
