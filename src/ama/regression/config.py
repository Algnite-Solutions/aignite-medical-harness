"""Strict site configuration; no model construction or credential resolution."""
from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit
import math

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


from ..catalog import Benchmark, REGISTRY, SAMPLE_LOCKS, CDM_RECONSTRUCTED_VERSION


class RegressionError(ValueError):
    """Only a fixed, public category may cross the CLI boundary."""
    def __init__(self, category: str):
        self.category = category
        super().__init__(category)


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Inference(Strict):
    thinking: bool = True
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=8192, gt=0)


class InferenceOverride(Strict):
    thinking: bool | None = None
    temperature: float | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def no_explicit_null(self):
        if any(getattr(self, key) is None for key in self.model_fields_set):
            raise ValueError('omit unset inference overrides instead of null')
        return self


class ModelCapabilities(Strict):
    vision: bool | None = None
    tools: bool | None = None


class Resource(Strict):
    directory: str = Field(min_length=1)
    lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


class InputResource(Resource):
    artifact_root: str | None = Field(default=None, min_length=1)


class EvaluationResource(Resource):
    targets_file: str = Field(min_length=1)
    rules_file: str = Field(min_length=1)


class ModelConfig(Strict):
    alias: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str = Field(pattern=r'^[A-Za-z_][A-Za-z0-9_]*$')
    # Null records an unverified capability; it must never satisfy a requirement.
    vision: bool | None
    tools: bool | None
    identity: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = Field(default=None, gt=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = None
    min_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    repetition_penalty: float | None = Field(default=None, gt=0)
    chat_template_kwargs: dict[str, JsonValue] | None = None
    tool_call_parser: Literal['antangel'] | None = None

    @model_validator(mode='after')
    def valid_endpoint(self):
        url = urlsplit(self.base_url)
        if url.scheme not in {'http', 'https'} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('invalid endpoint')
        if self.top_k is not None and self.top_k != -1 and self.top_k < 1:
            raise ValueError('invalid top_k')
        if not math.isfinite(self.temperature):
            raise ValueError('invalid temperature')
        return self

    def request_config(self):
        """Existing ama.Model options, without constructing it or reading a key."""
        fields = {'base_url', 'model', 'api_key_env', 'temperature', 'max_tokens',
                  'chat_template_kwargs', 'tool_call_parser', 'top_p', 'top_k', 'min_p',
                  'presence_penalty', 'repetition_penalty'}
        return self.model_dump(include=fields, exclude_none=True)


class Budget(Strict):
    max_calls_per_turn: int = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_run_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_cost_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    evidence: Literal['unmeasured', 'measured'] = 'unmeasured'


class ToolData(Strict):
    source_version: str = Field(min_length=1)
    transform_version: str = Field(min_length=1)
    data_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    database_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    index_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    status: Literal['unprepared', 'prepared']
    resource_root: str | None = Field(default=None, min_length=1)

    @model_validator(mode='after')
    def prepared_identity(self):
        if self.status == 'prepared' and not any((self.data_sha256, self.database_sha256, self.index_sha256)):
            raise ValueError('missing tool data identity')
        return self


class Scope(Strict):
    version: str = Field(min_length=1)
    scorer: str = Field(min_length=1)
    inputs: InputResource
    evaluation: EvaluationResource
    model: ModelConfig | None
    budget: Budget | None
    tool_data: ToolData | None = None


class Entry(Strict):
    enabled: bool
    inference: InferenceOverride | None = None
    view: Literal['interactive'] | None = None
    sample: Scope | None = None
    full: Scope | None = None


class Site(Strict):
    schema_name: Literal['ama-regression-site-v1', 'ama-regression-site-v2'] = Field(alias='schema')
    benchmarks: dict[str, Entry]
    nas_root: str | None = Field(default=None, min_length=1)
    inference: Inference | None = None

    @model_validator(mode='after')
    def known_entries(self):
        if self.schema_name == 'ama-regression-site-v1':
            if self.inference is not None or any(e.inference is not None for e in self.benchmarks.values()):
                raise ValueError('inference defaults require site v2')
        elif self.inference is None:
            self.inference = Inference()
        if not self.benchmarks or set(self.benchmarks) - REGISTRY.keys():
            raise ValueError('unknown or empty benchmarks')
        for name, entry in self.benchmarks.items():
            if name == 'mimic-cdm' and entry.enabled and entry.view != 'interactive':
                raise ValueError('interactive required')
            if name != 'mimic-cdm' and entry.view is not None:
                raise ValueError('unsupported view')
            spec = REGISTRY[name]
            for suite in ('sample', 'full'):
                scope = getattr(entry, suite)
                if scope is None:
                    continue
                if scope.scorer != spec.scorer:
                    raise ValueError('unknown or incompatible scorer')
                version = getattr(spec, suite + '_version')
                allowed_versions = {version}
                if name == 'mimic-cdm' and suite == 'sample':
                    allowed_versions.add(CDM_RECONSTRUCTED_VERSION)
                if version and scope.version not in allowed_versions:
                    raise ValueError('scope version mismatch')
        return self
