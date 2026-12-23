import json
import urllib.error
import urllib.request

import pytest

from ama.model import Model, ModelError, image


class Response:
    def __init__(self, value):
        self.value = value
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def read(self):
        return self.value


def model(monkeypatch, **kwargs):
    monkeypatch.setenv("TEST_KEY", "secret-not-logged")
    return Model("test", {"base_url": "https://example.test/v1", "model": "provider",
                          "api_key_env": "TEST_KEY", **kwargs})


def test_request_response_timeout_and_no_tools(monkeypatch):
    requests = []
    def respond(request, timeout):
        requests.append((json.loads(request.data), timeout))
        return Response(b'{"choices":[{"message":{"role":"assistant","content":"raw"}}],"usage":{"total_tokens":4}}')
    monkeypatch.setattr(urllib.request, "urlopen", respond)
    client = model(monkeypatch, chat_template_kwargs={"enable_thinking": False})
    assert client.complete([{"role": "user", "content": "hi"}])["content"] == "raw"
    payload, timeout = requests[0]
    assert timeout == 60 and "tools" not in payload
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert client.last_usage == {"total_tokens": 4}
    assert "secret-not-logged" not in json.dumps(client.config)


def test_tools_and_images_preserve_roles_and_ids(monkeypatch, tmp_path):
    path = tmp_path / "scan.jpg"
    path.write_bytes(b"fixture")
    history = [{"role": "user", "content": "start"},
               {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
               {"role": "tool", "tool_call_id": "x", "content": "scan"},
               {"role": "user", "content": [image(path)]}]
    def respond(request, timeout):
        payload = json.loads(request.data)
        assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "tool", "user"]
        assert payload["messages"][2]["tool_call_id"] == "x"
        assert "base64" in payload["messages"][3]["content"][0]["image_url"]["url"]
        assert payload["tools"] == [{"type": "function"}]
        return Response(b'{"choices":[{"message":{"content":"done"}}]}')
    monkeypatch.setattr(urllib.request, "urlopen", respond)
    model(monkeypatch).complete(history, tools=[{"type": "function"}])
    assert "base64" not in json.dumps(history)


@pytest.mark.parametrize("body", [b"invalid", b"{}", b"null", b'{"choices":[]}'])
def test_bad_api_responses_raise(monkeypatch, body):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: Response(body))
    with pytest.raises(ModelError):
        model(monkeypatch).complete([])


def test_http_tool_image_limit_is_explicit_no_rewrite_or_retry(monkeypatch, tmp_path):
    seen = []
    path = tmp_path / "scan.jpg"
    path.write_bytes(b"fixture")
    def fail(*a, **kw):
        seen.append(a)
        raise urllib.error.HTTPError("https://example.test", 400, "bad", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(ModelError, match="history was not rewritten"):
        model(monkeypatch).complete([{"role": "tool", "content": "image"},
                                     {"role": "user", "content": [image(path)]}])
    assert len(seen) == 1


def test_rate_limit_with_text_tools_has_no_image_hint(monkeypatch):
    def fail(*a, **kw):
        raise urllib.error.HTTPError("https://example.test", 429, "limited",
                                     {"Retry-After": "30", "X-RateLimit-Remaining-Tokens": "0",
                                      "Authorization": "secret-not-logged"}, None)
    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(ModelError, match=r"^model endpoint returned HTTP 429$") as raised:
        model(monkeypatch).complete([{"role": "tool", "content": "result"},
                                     {"role": "user", "content": [{"type": "text", "text": "text only"}]}])
    assert raised.value.http_status == 429
    assert raised.value.rate_limit_headers == {"retry-after": "30", "x-ratelimit-remaining-tokens": "0"}
    assert "secret-not-logged" not in str(raised.value.rate_limit_headers)


def test_registration_rejects_old_wire_and_missing_key(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        model(monkeypatch, wire="compact")
    monkeypatch.delenv("MEDAI_API_KEY", raising=False)
    config = tmp_path / 'models.json'
    config.write_text(json.dumps({'models': {'fixture': {'base_url': 'https://unused.invalid/v1',
        'model': 'fixture', 'api_key_env': 'MEDAI_API_KEY'}}}))
    with pytest.raises(ValueError, match="MEDAI_API_KEY"):
        Model.from_config("fixture", config)
    with pytest.raises(ValueError, match="unknown model"):
        Model.from_config("not-registered", config)


def test_dgx_registry_sends_no_placeholder_or_ambient_credentials(monkeypatch):
    requests = []

    def respond(request, timeout):
        requests.append(request)
        return Response(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    monkeypatch.delenv("DGX_API_KEY", raising=False)
    Model.from_config("dgx-qwen36").complete([])
    monkeypatch.setenv("DGX_API_KEY", "must-not-be-sent")
    Model.from_config("dgx-medval-4b").complete([])
    assert [(req.full_url, json.loads(req.data)["model"]) for req in requests] == [
        ("http://10.214.105.106:8000/v1/chat/completions", "qwen3.6"),
        ("http://10.214.105.106:18146/v1/chat/completions", "medval-4b:latest"),
    ]
    assert all(not req.has_header("Authorization") for req in requests)
    assert all(req.get_header("Content-type") == "application/json" for req in requests)


@pytest.mark.parametrize("alias", ["qwen3.8-flash", "qwen4-max", "deepseek-v4.1-flash"])
def test_dashscope_registry_requires_and_sends_its_key(monkeypatch, alias):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        Model.from_config(alias)

    def respond(request, timeout):
        assert request.full_url == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer synthetic-token"
        assert json.loads(request.data)["model"] == alias
        return Response(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "synthetic-token")
    Model.from_config(alias).complete([])


def test_unauthenticated_requests_require_explicit_dgx_configuration():
    external = {"model": "example", "base_url": "https://example.invalid/v1"}
    with pytest.raises(ValueError, match="api_key_env"):
        Model("test", external)
    with pytest.raises(ValueError, match="DGX"):
        Model("test", {**external, "auth": "none"})
    dgx = Model.from_config("dgx-qwen36").config
    with pytest.raises(ValueError, match="api_key_env"):
        Model("test", {**dgx, "api_key_env": "TEST_KEY"})
    with pytest.raises(ValueError, match="auth"):
        Model("test", {**dgx, "auth": "unknown"})


def test_antangel_parser_is_explicit_and_preserves_raw_response(monkeypatch):
    raw = '<tool_call>lookup\n<arg_key>key</arg_key><arg_value>alpha</arg_value>\n</tool_call>'
    requests = []
    def respond(request, timeout):
        requests.append(json.loads(request.data))
        return Response(json.dumps({'choices':[{'message':{'role':'assistant','content':raw}}]}).encode())
    monkeypatch.setattr(urllib.request, 'urlopen', respond)
    tools = [{'type':'function','function':{'name':'lookup','parameters':{'properties':{'key':{'type':'string'}}}}}]
    result = model(monkeypatch, tool_call_parser='antangel').complete([], tools)
    assert requests[-1]['tools'] == tools and requests[-1]['tool_choice'] == 'none'
    assert result['content'] == raw
    assert json.loads(result['tool_calls'][0]['function']['arguments']) == {'key':'alpha'}
    result = model(monkeypatch).complete([], tools)
    assert 'tool_choice' not in requests[-1] and 'tool_calls' not in result


@pytest.mark.parametrize('reasoning_fields,expected_characters', [
    ({'reasoning_content': 'private reasoning'}, 17),
    ({'reasoning': 'private reasoning'}, 17),
    ({'reasoning_content': '', 'reasoning': 'private reasoning'}, 17),
    ({'reasoning_content': 'private reasoning', 'reasoning': 'duplicate'}, 17),
    ({'reasoning_content': None, 'reasoning': None}, 0),
    ({'reasoning_content': {'private': 'reasoning'}, 'reasoning': []}, 0),
])
def test_reasoning_cap_metadata_has_finish_reason_without_reasoning_text(
        monkeypatch, reasoning_fields, expected_characters):
    payload={'choices':[{'finish_reason':'length','message':{'role':'assistant','content':None,
              **reasoning_fields}}],
             'usage':{'completion_tokens':2048,'completion_tokens_details':{'reasoning_tokens':2048}}}
    monkeypatch.setattr(urllib.request,'urlopen',lambda *a,**k:Response(json.dumps(payload).encode()))
    client=model(monkeypatch)
    client.complete([])
    assert client.last_response_metadata=={'finish_reason':'length','text_content_present':False,
        'reasoning_characters':expected_characters,'tool_call_count':0}
    assert 'private reasoning' not in json.dumps(client.last_response_metadata)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_logprobs_and_sampling_overrides_are_request_local(monkeypatch, tmp_path, api):
    registry = tmp_path / "models.json"
    config = {"base_url": "https://unused.invalid/v1", "api_key_env": "TEST_KEY",
              "model": "fixture", "max_top_logprobs": 5, "temperature": .6}
    if api == "responses":
        config["api"] = api
    registry.write_text(json.dumps({"models": {"fixture": config}}))
    monkeypatch.setenv("TEST_KEY", "synthetic")
    client = Model.from_config("fixture", registry)
    requests = []
    tokens = [{"token": "B", "logprob": -.1, "top_logprobs": [{"token": "A", "logprob": -3}]}]

    def respond(request, timeout):
        body = json.loads(request.data)
        requests.append(body)
        if api == "responses":
            part = {"type": "output_text", "text": "B"}
            result = {"status": "completed", "output": [{"type": "message", "content": [part]}]}
            if "message.output_text.logprobs" in body["include"]:
                part["logprobs"] = tokens
        else:
            choice = {"message": {"role": "assistant", "content": "B"}, "finish_reason": "stop"}
            result = {"choices": [choice]}
            if body.get("logprobs"):
                choice["logprobs"] = {"content": tokens}
        return Response(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    assert client.complete([], temperature=0, top_logprobs=5)["logprobs"] == tokens
    assert "logprobs" not in client.complete([])
    assert requests[0]["temperature"] == 0 and requests[0]["top_logprobs"] == 5
    assert requests[1]["temperature"] == .6 and "top_logprobs" not in requests[1]
    assert "logprobs" not in requests[1] and "message.output_text.logprobs" not in requests[1].get("include", [])
    assert all("max_top_logprobs" not in req for req in requests)
    assert client.config == config
    for invalid in (True, 0, 6):
        with pytest.raises(ValueError, match="top_logprobs"):
            client.complete([], top_logprobs=invalid)
    assert len(requests) == 2


@pytest.mark.parametrize("value", [True, 0, -1, 5.0, 21])
def test_invalid_logprob_capability(monkeypatch, value):
    with pytest.raises(ValueError, match="top_logprobs"):
        model(monkeypatch, max_top_logprobs=value)
