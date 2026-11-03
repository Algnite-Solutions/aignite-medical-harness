from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field

ID = Annotated[str, Field(pattern=r'^[A-Za-z0-9_-]{1,80}$')]

class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

class ReadRequest(Strict):
    case_id: ID
    sequence: ID
    question: str = Field(min_length=1, max_length=2000)
    slices: int = Field(default=16, ge=1, le=32)

class Entry(Strict):
    path: str
    sha256: str = Field(pattern=r'^[a-f0-9]{64}$')

class Observation(Strict):
    request: ReadRequest
    source: Literal['current_mri_model_observation'] = 'current_mri_model_observation'
    execution_success: Literal[True] = True
    format_valid: Literal[True] = True
    clinical_correctness: Literal['not_evaluated'] = 'not_evaluated'
    evidence_id: str
    model_revision: str
    preprocessing: str = 'ras-axial-percentile1-99-uniform-v1'
    volume_sha256: str
    original_shape: list[int]
    canonical_shape: list[int]
    indices: list[int]
    positions_ras_mm: list[list[float]]
    normalization_bounds: list[float]
    coverage: Literal['sampled_axial_slices_only'] = 'sampled_axial_slices_only'
    raw_answer: str = Field(min_length=1, max_length=16000)
