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


def test_thinking_sampling_and_reasoning_survive_tool_roundtrip(monkeypatch):
    options = {
        "temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.05,
        "max_tokens": 8192, "chat_template_kwargs": {"enable_thinking": True},
    }
    reply = {"role": "assistant", "content": None, "reasoning_content": "Use lookup for this request.",
             "tool_calls": [{"id": "lookup-1", "type": "function", "function": {
                 "name": "lookup", "arguments": '{"key":"alpha"}'}}]}
    requests = []

    def respond(request, timeout):
        requests.append(json.loads(request.data))
        return Response(json.dumps({"choices": [{"message": reply, "finish_reason": "tool_calls"}],
                                    "usage": {"reasoning_tokens": 7, "total_tokens": 25}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    client = model(monkeypatch, **options)
    history = [{"role": "user", "content": "Look up alpha."}]
    returned = client.complete(history, tools=[{"type": "function"}])
    assert returned == reply
    assert client.last_finish_reason == "tool_calls"
    assert client.last_usage["reasoning_tokens"] == 7
    assert all(requests[0][key] == value for key, value in options.items())
    assert "extra_body" not in requests[0]
    history.extend([returned, {"role": "tool", "tool_call_id": "lookup-1", "content": "found"}])
    client.complete(history, tools=[{"type": "function"}])
    assert requests[1]["messages"][1] == reply
    assert history[1] == reply


def test_finish_reason_and_usage_are_reset_after_failure_or_missing_metadata(monkeypatch):
    client = model(monkeypatch)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: Response(json.dumps({
        "choices": [{"message": {"content": "partial", "reasoning_content": "Still considering."},
                     "finish_reason": "length"}], "usage": {"total_tokens": 32}}).encode()))
    assert client.complete([])["content"] == "partial"
    assert client.last_finish_reason == "length" and client.last_usage == {"total_tokens": 32}

    def fail(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(ModelError):
        client.complete([])
    assert client.last_finish_reason is None and client.last_usage is None
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: Response(
        b'{"choices":[{"message":{"content":"done"}}]}'))
    assert client.complete([]) == {"content": "done"}
    assert client.last_finish_reason is None and client.last_usage is None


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


def test_named_tool_choice_is_explicit_and_not_sticky(monkeypatch):
    requests = []
    def respond(request, timeout):
        requests.append(json.loads(request.data))
        return Response(b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}')
    monkeypatch.setattr(urllib.request, 'urlopen', respond)
    client = model(monkeypatch)
    tools = [{'type': 'function', 'function': {'name': 'analyze_images', 'parameters': {'type': 'object'}}}]
    named = {'type': 'function', 'function': {'name': 'analyze_images'}}
    client.complete([{'role': 'user', 'content': 'image-1'}], tools=tools, tool_choice=named)
    client.complete([{'role': 'user', 'content': 'image-1'}], tools=tools)
    assert requests[0]['tool_choice'] == named
    assert 'tool_choice' not in requests[1]
    assert all('image_url' not in json.dumps(request['messages']) for request in requests)
