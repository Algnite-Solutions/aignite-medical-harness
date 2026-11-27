import json

import pytest

from ama.retrieval import load_retrieval_config
from ama.runner import execute
from tests.support.fakes import FakeModel
from tests.support.data import dataset


@pytest.mark.parametrize("value", [
    {}, [], {"api_key": "do-not-log"}, {"top_k": True}, {"top_k": 0},
    {"top_k": 11}, {"top_k": 3.0}, {"modality": "unknown"},
    {"dataset": "../unsafe"}, {"dataset": None},
])
def test_invalid_config_is_rejected_before_any_model_request(tmp_path, value):
    config = tmp_path / "retrieval.json"
    config.write_text(json.dumps(value))
    model = FakeModel()
    with pytest.raises(ValueError) as exc:
        execute(tmp_path / "not-read", model, retrieval_config=config)
    assert "do-not-log" not in str(exc.value)
    assert not model.requests


def test_config_requires_tools_and_image_search(tmp_path):
    config = tmp_path / "retrieval.json"
    config.write_text('{"top_k": 3}')
    model = FakeModel()
    with pytest.raises(ValueError, match="requires --tools"):
        execute(tmp_path / "not-read", model, retrieval_config=config)
    with pytest.raises(ValueError, match="exactly one image_search"):
        execute(dataset(tmp_path), model, tools_path="examples/tools.py",
                retrieval_config=config, runs_root=tmp_path / "runs")
    assert not model.requests


def test_partial_config_does_not_invent_unset_filters(tmp_path):
    config = tmp_path / "retrieval.json"
    config.write_text('{"modality": "xray"}')
    assert load_retrieval_config(config) == {"modality": "xray"}
    assert load_retrieval_config(None) is None


def test_off_preserves_unrelated_tools(tmp_path):
    from tests.support.fakes import call, calls, decision
    model = FakeModel(calls(call()), decision(), decision("t2"))
    run = execute(dataset(tmp_path), model, tools_path="examples/tools.py", retrieval_mode="off",
                  runs_root=tmp_path / "runs")
    assert model.requests[0][1][0]["function"]["name"] == "add"
    assert json.loads((run / "manifest.json").read_text())["termination"] == "completed"


def test_off_and_fixed_scope_are_not_silently_combined(tmp_path):
    config = tmp_path / "retrieval.json"
    config.write_text('{"top_k":3}')
    with pytest.raises(ValueError, match="cannot be combined"):
        execute(tmp_path, FakeModel(), retrieval_mode="off", retrieval_config=config)
