"""Run-fixed image-search arguments; does not perform retrieval or change agent policy."""
from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path

from .tools import Tool


def load_retrieval_config(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        raise ValueError("retrieval config must be a UTF-8 JSON object") from None
    if (not isinstance(config, dict) or not config
            or set(config) - {"dataset", "modality", "top_k"}):
        raise ValueError("retrieval config accepts only dataset, modality and top_k; supply at least one")
    # Reuse the HTTP client's selector contract without making a request.
    from .image_search_tools import _selectors
    if any(config[key] is None for key in config):
        raise ValueError("retrieval config values must not be null; omit unset fields")
    _selectors(config.get("dataset"), config.get("modality"))
    if "top_k" in config and (type(config["top_k"]) is not int or not 1 <= config["top_k"] <= 10):
        raise ValueError("retrieval top_k must be an integer between 1 and 10")
    return config


def configure_retrieval(tools: list[Tool], config: dict | None) -> list[Tool]:
    """Hide fixed arguments from the model and reject attempts to override them.

    Wrap each episode's bound tool, preserving its image-ID mapping, response
    validation and evidence IDs. Unconfigured tools/arguments keep their behavior.
    """
    if config is None:
        return tools
    matches = [tool for tool in tools if tool.name == "image_search"]
    if len(matches) != 1:
        raise ValueError("retrieval config requires exactly one image_search tool via --tools")
    original = matches[0]
    fixed = deepcopy(config)
    parameters = deepcopy(original.parameters)
    properties = parameters.get("properties", {})
    if set(fixed) - set(properties):
        raise ValueError("image_search tool does not support the configured retrieval arguments")
    try:
        inspect.signature(original.handler).bind_partial(**fixed)
    except TypeError:
        raise ValueError("image_search handler does not support the configured retrieval arguments") from None
    for key in fixed:
        properties.pop(key)
    parameters["required"] = [key for key in parameters.get("required", []) if key not in fixed]

    def invoke(**arguments):
        for key, value in fixed.items():
            if key in arguments and (type(arguments[key]) is not type(value) or arguments[key] != value):
                raise ValueError(f"{key} is fixed by the run retrieval config")
        # Delegate to the original Tool so its argument/result checks remain active.
        return original.invoke(json.dumps({**arguments, **fixed}, ensure_ascii=False))

    configured = Tool(
        name=original.name,
        description=("Run-fixed retrieval arguments (cannot be overridden): "
                     + json.dumps(fixed, ensure_ascii=False, sort_keys=True) + ". " + original.description),
        parameters=parameters, handler=invoke,
    )
    return [configured if tool is original else tool for tool in tools]
