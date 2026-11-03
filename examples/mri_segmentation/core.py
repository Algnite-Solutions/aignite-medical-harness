"""Geometry and provenance primitives. No patient metadata is emitted."""
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage
from PIL import Image

REVISION = 'c59be95b839252dd993e1e32ff3369168d9f4eab'
PROTOCOL = dict(revision=REVISION, version=2, threads_resample=2, threads_save=1, torch_threads=4, gpu_memory_fraction=.15, fast=False, device='gpu',
                connectivity=26, margin_mm=10, max_voxels=64000000,
                max_file_bytes=536870912, geometry_atol=1e-5)
TASKS = {'total_mr': 'liver', 'liver_lesions_mr': 'liver_lesions'}

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def resolve(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('invalid_source')
    if path.stat().st_size > PROTOCOL['max_file_bytes']:
        raise ValueError('file_limit')
    return path

def load(path):
    img = nib.load(path)
    if len(img.shape) != 3 or min(img.shape) < 1 or np.prod(img.shape) > PROTOCOL['max_voxels']:
        raise ValueError('invalid_dimensions')
    if img.header.get_xyzt_units()[0] != 'mm':
        raise ValueError('spatial_units_must_be_mm')
    if not (img.header['sform_code'] or img.header['qform_code']):
        raise ValueError('missing_transform')
    a = img.affine
    spacing = np.asarray(img.header.get_zooms())
    if not np.isfinite(a).all() or abs(np.linalg.det(a[:3,:3])) < 1e-9:
        raise ValueError('invalid_affine')
    if not np.allclose(np.linalg.norm(a[:3,:3], axis=0), spacing, atol=1e-5):
        raise ValueError('inconsistent_spacing')
    data = img.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError('nonfinite_data')
    return img, data

def cache_key(source_hash, task, weights_hash, sequence):
    return hashlib.sha256(json.dumps(dict(source=source_hash, task=task, weights=weights_hash,
        sequence=sequence, protocol=PROTOCOL), sort_keys=True).encode()).hexdigest()

def measure(source, mask_path, output):
    img, data = load(source)
    mask, values = load(mask_path)
    if mask.shape != img.shape or not np.allclose(mask.affine, img.affine, atol=1e-5, rtol=0) or not np.allclose(mask.header.get_zooms(), img.header.get_zooms(), atol=1e-5, rtol=0):
        raise ValueError('geometry_mismatch')
    if not np.isin(values, [0,1]).all():
        raise ValueError('nonbinary_mask')
    binary = values.astype(bool)
    labels, count = ndimage.label(binary, structure=np.ones((3,3,3)))
    voxel_mm3 = float(abs(np.linalg.det(img.affine[:3,:3])))
    sizes = np.bincount(labels.ravel())[1:]
    z = int(np.argmax(binary.sum(axis=(0,1)))) if binary.any() else data.shape[2]//2
    lo, hi = np.percentile(data, [1,99])
    if hi <= lo:
        raise ValueError('constant_input')
    grey = (np.clip((data[:,:,z].T-lo)/(hi-lo),0,1)*255).astype('uint8')
    rgb = np.repeat(grey[:,:,None],3,axis=2)
    selected = binary[:,:,z].T
    rgb[selected] = (rgb[selected]*0.5 + np.array([127,0,0])).astype('uint8')
    render(rgb, img.header.get_zooms()).save(output/'full.png')
    bounds = None
    if binary.any():
        points = np.where(binary)
        margin = np.ceil(10 / np.asarray(img.header.get_zooms())).astype(int)
        start = np.maximum([p.min() for p in points]-margin,0)
        stop = np.minimum(np.array([p.max()+1 for p in points])+margin,img.shape)
        bounds = [start.tolist(),stop.tolist()]
        render(rgb[start[1]:stop[1],start[0]:stop[0]], img.header.get_zooms()).save(output/'crop.png')
        crop = img.slicer[tuple(slice(int(a),int(b)) for a,b in zip(start,stop))]
        nib.save(crop, output/'crop.nii.gz')
    return dict(status='empty_mask' if not binary.any() else 'review_required',
        volume_ml=float(binary.sum()*voxel_mm3/1000), voxel_volume_mm3=voxel_mm3,
        method='foreground voxels * abs(det(affine[:3,:3])) / 1000',
        component_count=int(count), component_rule='26-connected foreground; not true lesion count',
        largest_component_volumes_ml=sorted((sizes*voxel_mm3/1000).tolist(),reverse=True)[:20],
        shape=list(img.shape), affine=img.affine.tolist(), spacing=list(map(float,img.header.get_zooms())),
        crop_bounds=bounds, slice_index=z, warning='Prediction, not ground truth; empty mask does not exclude lesions. Native voxel-axis preview; consult affine for orientation.')


def render(pixels, spacing):
    image = Image.fromarray(pixels)
    width, height = image.width * spacing[0], image.height * spacing[1]
    scale = 1024 / max(width, height)
    return image.resize((max(1, round(width*scale)), max(1, round(height*scale))))
