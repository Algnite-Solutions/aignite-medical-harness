"""Explicit, task-independent research configuration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..data import NON_VISIBLE_DATA_FILES


class InputOriginMap(BaseModel):
    model_config = ConfigDict(extra='forbid')
    path: Path
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


class InputFile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$')
    path: Path
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    origins: InputOriginMap | None = None


class ResearchConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: Literal[1] = 1
    image: str = Field(min_length=1)
    inherit_parent_model: bool = True
    model: str | None = Field(default=None, min_length=1)
    model_config_path: Path | None = None
    inputs: list[InputFile] = Field(default_factory=list, max_length=64)
    data_class: Literal['synthetic', 'private'] = 'private'
    isolation_receipt: Path | None = None
    require_sealed_research: bool = False
    memory_mib: int = Field(default=4096, ge=256, le=4096)
    cpus: float = Field(default=2, gt=0, le=2, allow_inf_nan=False)
    workspace_mib: int = Field(default=512, ge=1, le=512)
    child_calls: int = Field(default=40, ge=1, le=40)
    model_retries: int = Field(default=2, ge=0, le=3, strict=True)
    model_call_seconds: float = Field(default=120, gt=0, le=600, allow_inf_nan=False)
    exec_calls: int = Field(default=24, ge=1, le=24)
    command_seconds: float = Field(default=120, gt=0, le=120, allow_inf_nan=False)
    case_seconds: float = Field(default=900, gt=30, le=900, allow_inf_nan=False)
    cleanup_seconds: float = Field(default=30, ge=5, le=30, allow_inf_nan=False)

    @model_validator(mode='after')
    def validate_limits(self):
        if not self.inherit_parent_model and (not self.model or self.model_config_path is None):
            raise ValueError('explicit research model requires model and model_config_path')
        if self.cleanup_seconds >= self.case_seconds:
            raise ValueError('cleanup reserve must be shorter than case budget')
        if len({x.name for x in self.inputs}) != len(self.inputs):
            raise ValueError('duplicate research input names')
        if any(x.name.casefold() in NON_VISIBLE_DATA_FILES or x.path.name.casefold() in NON_VISIBLE_DATA_FILES
               for x in self.inputs):
            raise ValueError('evaluator files are not research inputs')
        if self.data_class == 'private' and self.isolation_receipt is None:
            raise ValueError('private data requires a passing Docker isolation receipt')
        return self

    @classmethod
    def load(cls, value):
        if isinstance(value, cls):
            return value
        path = Path(value).resolve(strict=True)
        obj = cls.model_validate(json.loads(path.read_text()))
        if obj.model_config_path is not None:
            obj.model_config_path = (path.parent / obj.model_config_path).resolve()
        if obj.isolation_receipt:
            obj.isolation_receipt = (path.parent / obj.isolation_receipt).resolve()
        for item in obj.inputs:
            item.path = (path.parent / item.path).absolute()
            if item.origins:
                item.origins.path = (path.parent / item.origins.path).absolute()
        return obj


def validate_mode(*, mode, concurrency, recovery, resume_runs, max_run_seconds,
                  output_contract_version, decision_prompt):
    if (mode not in {'run', 'chat'} or concurrency != 1 or recovery is not None or resume_runs
            or max_run_seconds is not None or output_contract_version != 3 or decision_prompt is not None):
        raise ValueError('research v1 requires serial run/chat, output v3, no recovery/resume/shared run budget')
