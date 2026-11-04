"""Wire contracts and bounded image content, independent of HTTP and adapters."""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

PROTOCOL = 'ama-tools-v1'
MAX_BODY = 32 * 1024 * 1024
MAX_IMAGE = 4 * 1024 * 1024
MAX_IMAGES = 4
MAX_PIXELS = 20_000_000
MEDIA = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/webp': '.webp', 'image/gif': '.gif'}


class RemoteError(ValueError):
    def __init__(self, category, status=400):
        self.category, self.status = category, status
        super().__init__(category)


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class ToolSpec(Strict):
    name: str = Field(min_length=1, max_length=128)
    description: str
    parameters: dict[str, JsonValue]

    def definition(self):
        return {'type': 'function', 'function': self.model_dump()}


class ImageContent(Strict):
    evidence_id: str = Field(min_length=1, max_length=256)
    media_type: Literal['image/png', 'image/jpeg', 'image/webp', 'image/gif']
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    data_base64: str = Field(max_length=4 * ((MAX_IMAGE + 2) // 3))

    def decode(self):
        from PIL import Image
        try:
            value = base64.b64decode(self.data_base64, validate=True)
            if not value or len(value) > MAX_IMAGE or hashlib.sha256(value).hexdigest() != self.sha256:
                raise ValueError()
            with Image.open(BytesIO(value)) as image:
                expected = {'PNG': 'image/png', 'JPEG': 'image/jpeg', 'WEBP': 'image/webp', 'GIF': 'image/gif'}
                if expected.get(image.format) != self.media_type or image.width * image.height > MAX_PIXELS:
                    raise ValueError()
                image.verify()
            return value
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise RemoteError('image_invalid') from None


class DataIdentity(Strict):
    version: str = Field(min_length=1)
    registration_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    database_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    input_lock_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    adapter: str
    adapter_version: str


class Info(Strict):
    protocol: Literal['ama-tools-v1'] = PROTOCOL
    code_version: str = Field(min_length=1)
    environment_id: str = Field(min_length=1)
    tool_schema_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    tools: list[ToolSpec]
    data: DataIdentity
    readiness: Literal['ready'] = 'ready'
    image_tools: bool = False
    max_image_bytes: int = MAX_IMAGE
    max_images: int = MAX_IMAGES
    cleanup_failures: int = Field(default=0, ge=0)


class SessionRequest(Strict):
    session_id: str = Field(pattern=r'^[a-f0-9]{32}$')  # chosen before POST, so finally can DELETE after a lost reply
    episode_id: str = Field(min_length=1, max_length=256)
    data_version: str = Field(min_length=1)
    registration_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    tool_schema_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


class EvidenceRequest(Strict):
    turn_id: str = Field(min_length=1, max_length=256)
    evidence_ids: list[str] = Field(max_length=256)
    images: list[ImageContent] = Field(default_factory=list, max_length=MAX_IMAGES)


class CallRequest(Strict):
    call_id: str = Field(min_length=1, max_length=256)
    tool: str = Field(min_length=1, max_length=128)
    arguments: dict[str, JsonValue]


class CallResponse(Strict):
    session_id: str
    call_id: str
    tool: str
    status: Literal['ok', 'partial', 'error']
    text: str = Field(default='', max_length=2 * 1024 * 1024)
    evidence_ids: list[str] = Field(default_factory=list)
    images: list[ImageContent] = Field(default_factory=list, max_length=MAX_IMAGES)
    error: str | None = Field(default=None, pattern=r'^[a-z][a-z0-9_]{0,95}$')

    @model_validator(mode='after')
    def consistent_status(self):
        if self.status == 'ok' and self.error is not None:
            raise ValueError('successful result cannot contain an error')
        if self.status != 'ok' and self.error is None:
            raise ValueError('failed result requires an error')
        if self.status == 'error' and (self.images or self.evidence_ids):
            raise ValueError('failed result cannot release evidence')
        if (any(not value.strip() for value in self.evidence_ids)
                or len(set(self.evidence_ids)) != len(self.evidence_ids)):
            raise ValueError('invalid evidence IDs')
        image_ids = [image.evidence_id for image in self.images]
        if len(set(image_ids)) != len(image_ids) or not set(image_ids) <= set(self.evidence_ids):
            raise ValueError('image evidence IDs must be uniquely released')
        return self


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tool_specs(tools):
    specs = [ToolSpec(name=t.name, description=t.description, parameters=t.parameters) for t in tools]
    if not specs or len({t.name for t in specs}) != len(specs):
        raise RemoteError('tool_schema_invalid')
    for spec in specs:
        parameter_validator(spec.parameters)
    return specs


def schema_digest(specs):
    return canonical([s.model_dump() for s in specs])


def parameter_validator(schema):
    # jsonschema is optional; never imported by core Tool/Agent or offline check.
    from jsonschema import Draft202012Validator
    def safe(value):
        if isinstance(value, dict):
            if '$ref' in value or '$dynamicRef' in value:
                raise RemoteError('schema_reference_unsupported')
            for child in value.values():
                safe(child)
        elif isinstance(value, list):
            for child in value:
                safe(child)
    safe(schema)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)
