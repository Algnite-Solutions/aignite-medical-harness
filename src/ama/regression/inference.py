"""One key-free resolver for regression check, execution and recorded identity."""
from copy import deepcopy
from urllib.parse import urlsplit

from .config import ModelConfig, RegressionError
from .inputs import canonical


def resolve_inference(site, benchmark, model, *, thinking_adapter=None):
    """Return a new request config; never change aliases or legacy scope settings."""
    resolved = deepcopy(model)
    if site.schema_name == 'ama-regression-site-v1':
        return resolved
    values = site.inference.model_dump()
    override = site.benchmarks[benchmark].inference
    if override is not None:
        values.update(override.model_dump(exclude_unset=True))
    requested = str(model.get('model', '')).lower()
    verified = (
        thinking_adapter == 'qwen_chat_template' and requested.startswith('qwen')
        or thinking_adapter == 'discovery_sage_chat_template'
        and requested == 'sage-a1.5'
        and urlsplit(model.get('base_url', '')).hostname == 'discovery-api.intern-ai.org.cn'
    )
    if not verified:
        raise RegressionError('thinking_mapping_unsupported')
    template = resolved.get('chat_template_kwargs', {})
    if not isinstance(template, dict):
        raise RegressionError('model_template_invalid')
    resolved['chat_template_kwargs'] = {**template, 'enable_thinking': values['thinking']}
    resolved.update(temperature=values['temperature'], max_tokens=values['max_tokens'])
    # Strict validation without constructing Model or resolving credentials.
    ModelConfig.model_validate(dict(resolved, alias='resolved', vision=None, tools=None))
    return resolved


def inference_identity(model):
    """Provider options only; endpoint/key-variable identifiers stay private."""
    return {'config_sha256': canonical(model), 'request_parameters': {
        key: deepcopy(value) for key, value in model.items()
        if key not in {'base_url', 'model', 'api_key_env'}}}


def capability_issues(name, capabilities):
    from .config import REGISTRY
    if capabilities is None:
        return ['model_capability_unverified']
    required = [getattr(capabilities, key) for key in ('vision', 'tools') if getattr(REGISTRY[name], key)]
    if False in required:
        return ['model_capability_missing']
    if None in required:
        return ['model_capability_unverified']
    return []
