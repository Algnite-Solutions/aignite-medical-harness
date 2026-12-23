"""Generic stateless Responses API transport; preserves complete output items.

No automatic retries, tier/model fallback, task-specific fields, or server-side
conversation storage. Tool schemas retain the existing non-strict AMA behavior.
"""
from __future__ import annotations

import copy
import http.client
import json
import math
import os
import urllib.error
import urllib.request

from .model import Model, ModelError, connection_model_error, http_model_error, wire_messages


def response_input(history):
    result = []
    for message in history:
        if message.get('role') == 'assistant' and '_responses_output' in message:
            result.extend(copy.deepcopy(message['_responses_output']))
        elif message.get('role') == 'tool':
            result.append({'type': 'function_call_output', 'call_id': message['tool_call_id'],
                           'output': message['content']})
        else:
            wired = wire_messages([message])[0]
            value = wired.get('content')
            if isinstance(value, list):
                parts = []
                for part in value:
                    if part['type'] == 'text':
                        parts.append({'type': 'input_text', 'text': part['text']})
                    elif part['type'] == 'image_url':
                        parts.append({'type': 'input_image', 'image_url': part['image_url']['url']})
                    else:
                        raise ModelError('unsupported Responses input part')
                value = parts
            result.append({'role': message['role'], 'content': value})
    return result


class ResponsesModel(Model):
    def __init__(self, name, config, timeout=60):
        allowed = {'api', 'base_url', 'model', 'api_key_env', 'reasoning_effort',
                   'service_tier', 'max_output_tokens', 'temperature', 'max_top_logprobs'}
        if set(config) - allowed:
            raise ValueError('unsupported Responses model options: ' + str(sorted(set(config) - allowed)))
        if 'max_top_logprobs' in config:
            self._validate_logprobs(config['max_top_logprobs'])
        for key in ('base_url', 'model', 'api_key_env'):
            if not isinstance(config.get(key), str) or not config[key]:
                raise ValueError('missing Responses model option: ' + key)
        if config.get('api') != 'responses':
            raise ValueError('Responses model requires api=responses')
        if config.get('service_tier', 'auto') not in {'auto', 'default', 'flex', 'priority'}:
            raise ValueError('invalid Responses service_tier')
        if 'reasoning_effort' in config and config['reasoning_effort'] not in {'none', 'minimal', 'low', 'medium', 'high', 'xhigh'}:
            raise ValueError('invalid Responses reasoning_effort')
        if 'max_output_tokens' in config and (type(config['max_output_tokens']) is not int or config['max_output_tokens'] < 1):
            raise ValueError('max_output_tokens must be a positive integer')
        if 'temperature' in config and (isinstance(config['temperature'], bool) or not isinstance(config['temperature'], (int, float))
                                       or not math.isfinite(config['temperature']) or not 0 <= config['temperature'] <= 2):
            raise ValueError('invalid Responses temperature')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        self.name, self.config, self.timeout = name, dict(config), timeout
        self._key = os.environ.get(config['api_key_env'])
        if not self._key:
            raise ValueError('missing API key environment variable: ' + config['api_key_env'])
        self.last_usage = self.last_response_metadata = None

    def complete(self, history, tools=None, *, temperature=None, top_logprobs=None):
        self.last_usage = self.last_response_metadata = None
        payload = {'model': self.config['model'], 'input': response_input(history), 'store': False,
                   'include': ['reasoning.encrypted_content']}
        for key in ('service_tier', 'max_output_tokens', 'temperature'):
            if key in self.config:
                payload[key] = self.config[key]
        if temperature is not None:
            payload['temperature'] = temperature
        if top_logprobs is not None:
            self._validate_logprobs(top_logprobs, self.config.get('max_top_logprobs', 20))
            payload['include'].append('message.output_text.logprobs')
            payload['top_logprobs'] = top_logprobs
        if 'reasoning_effort' in self.config:
            payload['reasoning'] = {'effort': self.config['reasoning_effort']}
        if tools:
            payload['tools'] = [{'type': 'function', **definition['function'], 'strict': False} for definition in tools]
            payload['parallel_tool_calls'] = False
        request = urllib.request.Request(self.config['base_url'].rstrip('/') + '/responses',
                    data=json.dumps(payload, ensure_ascii=False).encode(),
                    headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self._key}, method='POST')
        self._before_request()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            self._on_http_error(exc.code)
            raise http_model_error(f'Responses endpoint returned HTTP {exc.code}', exc) from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            self.last_response_metadata = {'transport_error': type(exc).__name__, 'usage_unknown': True}
            raise connection_model_error('Responses connection failed: ', exc) from None
        except (ValueError, UnicodeError):
            raise ModelError('Responses endpoint returned invalid JSON') from None
        try:
            usage = data.get('usage')
            if isinstance(usage, dict):
                self.last_usage = {'prompt_tokens': usage.get('input_tokens', 0),
                                   'completion_tokens': usage.get('output_tokens', 0),
                                   'total_tokens': usage.get('total_tokens', 0),
                                   'input_tokens_details': usage.get('input_tokens_details', {}),
                                   'output_tokens_details': usage.get('output_tokens_details', {})}
            self.last_response_metadata = {'response_id': data.get('id'), 'status': data.get('status'),
                'model': data.get('model'), 'requested_service_tier': self.config.get('service_tier', 'auto'),
                'service_tier': data.get('service_tier'), 'incomplete_details': data.get('incomplete_details')}
            if data.get('status') != 'completed':
                raise ModelError('Responses output incomplete or failed; no automatic replay')
            output = data['output']
            if not isinstance(output, list) or not all(isinstance(x, dict) for x in output):
                raise ValueError('invalid output items')
            texts, calls, tokens = [], [], []
            for item in output:
                if item.get('type') == 'message':
                    for part in item.get('content', []):
                        if part.get('type') == 'output_text':
                            texts.append(part['text'])
                            if top_logprobs is not None:
                                tokens.extend(part.get('logprobs') or [])
                elif item.get('type') == 'function_call':
                    calls.append({'id': item['call_id'], 'type': 'function',
                                  'function': {'name': item['name'], 'arguments': item['arguments']}})
            if not calls and not texts:
                raise ModelError('Responses output contains neither text nor function calls')
            reply = {'role': 'assistant', 'content': '\n'.join(texts) if texts else None,
                     '_responses_output': copy.deepcopy(output)}
            if top_logprobs is not None:
                reply['logprobs'] = tokens
            if calls:
                reply['tool_calls'] = calls
            return reply
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ModelError('invalid Responses output: ' + type(exc).__name__) from None
