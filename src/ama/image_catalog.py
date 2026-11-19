"""Diagnosis-free image catalog. Only controlled modality labels reach the Agent."""
from collections.abc import Mapping

MODALITIES = frozenset({
    'X-ray', 'CT', 'MRI', 'Ultrasound', 'Clinical photography', 'Pathology',
    'Nuclear medicine & Molecular imaging', 'Non-modality / Workflow / Post-processing', 'Endoscopy',
})
SUB_MODALITIES = frozenset({
    'Plain radiograph', 'Contrast-enhanced CT', 'Conventional MRI', 'Diffusion MRI',
    'B-mode ultrasound', 'Non-contrast CT', 'HRCT / Thin-slice CT', 'Doppler ultrasound',
    'Other_MRI', 'Intraoperative photo', 'Histology (H&E)', 'Other_CT', 'Planar scintigraphy',
    '3D post-processing', 'Annotated figure / diagram', 'Fluoroscopy', 'GI endoscopy',
    'CT Angiography', 'Reconstruction / Image manipulation', 'Bronchoscopy', 'Hybrid: SPECT-CT',
    'External clinical photo', 'Mammography', 'Perfusion MRI', 'Other_Endoscopy',
    'Immunohistochemistry', 'MR Angiography / Venography', 'PET', 'Interventional / Procedure US',
    'Cytology', 'Other_Pathology', 'PACS / Teleradiology screenshot', 'Hybrid: PET-CT',
    'Catheter angiography / DSA', 'Other_ClinicalPhoto', 'Functional MRI',
    'Contrast-enhanced ultrasound', 'MR Spectroscopy', 'CT Perfusion', 'Elastography',
    'Hybrid: PET-MR', 'Ophthalmic photo',
})


def safe_image_metadata(value):
    value = value if isinstance(value,Mapping) else {}
    result = {}
    for key,allowed in [('modality',MODALITIES),('sub_modality',SUB_MODALITIES)]:
        item = value.get(key)
        result[key] = item if isinstance(item,str) and item in allowed else 'unknown'
    return result


def format_image_catalog(image_ids, metadata=None):
    ids = list(image_ids)
    if metadata is None:
        return 'Image IDs: '+', '.join(ids)+'.'
    lines = ['Image evidence catalog (modality labels are metadata, not image findings):']
    for key in ids:
        item = safe_image_metadata(metadata.get(key))
        lines.append(f"{key}: modality={item['modality']}, sub_modality={item['sub_modality']}")
    return '\n'.join(lines)
