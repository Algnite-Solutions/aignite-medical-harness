"""工具是显式的 schema + Python 函数；不从模型文本执行代码。"""
from __future__ import annotations

import copy
import importlib.util
import ast
import hashlib
import inspect
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .model import image

_MODULE_CACHE: dict[Path, object] = {}
_MODULE_IDENTITIES: dict[Path, dict] = {}
_LOADED_SOURCE_HASHES: dict[str, str] = {}


def local_tool_identity(path):
    """Bind an explicit Python entrypoint and its static local source dependencies.

    Dynamic imports in user tool sources cannot be locked this way, so recovery
    rejects them instead of claiming that an incomplete fingerprint is reliable.
    """
    if path is None:
        return None
    entry = Path(path).resolve(strict=True)
    package = Path(__file__).resolve().parent
    roots = (entry.parent, package.parent)
    pending, sources = [entry], {}
    while pending:
        current = pending.pop().resolve()
        if str(current) in sources:
            continue
        raw = current.read_bytes()
        sources[str(current)] = hashlib.sha256(raw).hexdigest()
        tree = ast.parse(raw, filename=str(current))
        for node in ast.walk(tree):
            if package not in current.parents and isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
                if name in {'__import__', 'import_module', 'spec_from_file_location', 'exec', 'eval', 'run_path', 'run_module'}:
                    raise ValueError('dynamic local tool dependencies cannot be fingerprinted for recovery')
            candidates = []
            if isinstance(node, ast.Import):
                candidates = [root.joinpath(*alias.name.split('.')) for root in roots for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                bases = roots
                if node.level:
                    base = current.parent
                    for _ in range(node.level - 1):
                        base = base.parent
                    bases = (base,)
                for base in bases:
                    module = base.joinpath(*(node.module or '').split('.'))
                    candidates.extend([module, *(module / alias.name for alias in node.names if alias.name != '*')])
            for candidate in candidates:
                for source in (candidate.with_suffix('.py'), candidate / '__init__.py'):
                    if source.is_file():
                        pending.append(source)
                        ancestor = source.parent
                        while (ancestor / '__init__.py').is_file():
                            pending.append(ancestor / '__init__.py')
                            ancestor = ancestor.parent
    identity = {'entrypoint': str(entry), 'sources': dict(sorted(sources.items()))}
    if any(name in _LOADED_SOURCE_HASHES and _LOADED_SOURCE_HASHES[name] != sha for name, sha in sources.items()):
        raise ValueError('local tool implementation fingerprint changed; restart before loading changed sources')
    for loaded in _MODULE_IDENTITIES.values():
        if any(name in loaded['sources'] and loaded['sources'][name] != sha for name, sha in sources.items()):
            raise ValueError('local tool implementation fingerprint changed; restart before loading changed sources')
    _MODULE_IDENTITIES[entry] = identity
    return identity


@dataclass
class ToolResult:
    text: str = ""
    images: list[str | Path] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None
    # Research diagnostics stay separate from the observation returned to the model.
    metadata: dict = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable
    on_images: Callable[[dict[str, Path]], None] | None = None
    image_delivery: str = "tool_only"

    def definition(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}

    def invoke_call(self, arguments: str, call_id: str) -> ToolResult:
        """Per-call hook; remote implementations preserve the model call ID."""
        return self.invoke(arguments)

    def invoke(self, arguments: str) -> ToolResult:
        args = json.loads(arguments)
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be a JSON object")
        inspect.signature(self.handler).bind(**args)
        result = self.handler(**args)
        if not isinstance(result, ToolResult):
            result = ToolResult(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))
        if not isinstance(result.text, str):
            raise ValueError("ToolResult.text must be a string")
        if not isinstance(result.metadata, dict):
            raise ValueError("ToolResult.metadata must be a dict")
        json.dumps(result.metadata)
        if not isinstance(result.evidence_ids, list) or not all(
                isinstance(value, str) and value.strip() for value in result.evidence_ids):
            raise ValueError("tool evidence IDs must be non-empty strings")
        # Recognize explicit structured errors, never guess from natural prose.
        if result.status == "ok":
            try:
                payload = json.loads(result.text)
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) and (payload.get("error") or payload.get("status") == "error"):
                result = ToolResult(result.text, status="error", error="tool_reported_error",
                                    metadata=result.metadata)
        if result.status not in {"ok", "partial", "error"}:
            raise ValueError("invalid tool result status")
        if result.status != "ok" and not result.error:
            raise ValueError("failed tool results require an error category")
        if result.status == "ok" and result.error is not None:
            raise ValueError("successful tool result cannot contain an error")
        if result.status == "error" and (result.images or result.evidence_ids):
            raise ValueError("failed tool result cannot release evidence")
        # 在记为成功工具结果之前检查图像路径；错误可回传模型修正。
        return ToolResult(result.text, [image(path)["path"] for path in result.images],
                          list(dict.fromkeys(result.evidence_ids)), result.status, result.error,
                          copy.deepcopy(result.metadata))


def load_tools(path: str | Path | None, *, dataset_dir: Path | None = None,
               episode_id: str | None = None) -> list[Tool]:
    if path is None:
        return []
    resolved = Path(path).resolve()
    module = _MODULE_CACHE.get(resolved)
    if resolved in _MODULE_IDENTITIES:
        local_tool_identity(resolved)
    if module is None:
        spec = importlib.util.spec_from_file_location("_ama_user_tools", resolved)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load tools file: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        raw = resolved.read_bytes()
        expected = _MODULE_IDENTITIES.get(resolved, {}).get('sources', {}).get(str(resolved))
        if expected is not None and expected != hashlib.sha256(raw).hexdigest():
            raise ValueError('local tool implementation fingerprint changed during loading')
        exec(compile(raw, str(resolved), 'exec'), module.__dict__)
        _MODULE_CACHE[resolved] = module
        # Recovery compares against source captured when this module was loaded.
        _LOADED_SOURCE_HASHES[str(resolved)] = hashlib.sha256(raw).hexdigest()
    factory = getattr(module, "make_tools", None)
    tools = factory(dataset_dir, episode_id) if callable(factory) else getattr(module, "TOOLS", None)
    if not isinstance(tools, list) or not all(isinstance(t, Tool) for t in tools):
        raise ValueError("tools file must export TOOLS: list[Tool]")
    return tools
