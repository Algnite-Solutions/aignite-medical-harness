import json
from types import SimpleNamespace

import pytest

from ama.confidence_guidance import (
    LEGACY_DESCRIPTION_GUIDANCE, LEGACY_PROBABILITY_GUIDANCE, TOOL_CONFIDENCE_GUIDANCE, with_tool_confidence,
)
from ama.web import WebApp, DEFAULT_SYSTEM
from ama.web_medthink import MEDTHINK_SYSTEM
from ama.web_search import engine
from tests.support.fakes import FakeModel


def app(tmp_path,model=None):
    config=tmp_path/'ama.json'
    config.write_text(json.dumps({'models':{'qwen35':{'model':'Qwen3.5-9B','base_url':'http://127.0.0.1:1/v1'}}}))
    return WebApp(config_path=config,runs_root=tmp_path/'runs',model_factory=lambda *a:model or FakeModel('Done.'))


def test_shared_defaults_explain_answer_reliability_once():
    for text in [DEFAULT_SYSTEM,MEDTHINK_SYSTEM,engine().SYSTEM]:
        assert text.count(TOOL_CONFIDENCE_GUIDANCE)==1
        assert 'how reliable its answer about the image is' in text
        assert 'when deciding what to inspect next and what conclusion to give' in text
    custom='A custom medical system prompt.'
    assert with_tool_confidence(with_tool_confidence(custom))==with_tool_confidence(custom)
    assert 'Diagnostic confidence: <number from 0.0000 to 1.0000>' in DEFAULT_SYSTEM


def test_old_custom_prompt_is_augmented_in_actual_agent_input(tmp_path):
    model=FakeModel('Done.');web=app(tmp_path,model)
    snapshot=web.create_session({'system':'An older custom system.','tools':['image_expert_with_confidence']})
    assert snapshot['config']['system'].startswith('An older custom system.')
    assert snapshot['effective_system'].count(TOOL_CONFIDENCE_GUIDANCE)==1
    session=web.sessions[snapshot['id']];session.submit('Review this case.',[])
    assert session.completed.wait(3)
    assert model.requests[0][0][0]['content']==snapshot['effective_system']


@pytest.mark.parametrize('legacy', [LEGACY_DESCRIPTION_GUIDANCE, LEGACY_PROBABILITY_GUIDANCE])
def test_old_builtin_confidence_paragraph_is_replaced_for_new_sessions(legacy):
    prior = 'Keep this custom instruction.\n\n' + legacy
    actual = with_tool_confidence(prior)
    assert actual.startswith('Keep this custom instruction.')
    assert legacy not in actual
    assert actual.count(TOOL_CONFIDENCE_GUIDANCE) == 1


def test_search_augments_custom_prompt_before_launching_worker(tmp_path,monkeypatch):
    web=app(tmp_path)
    web.medthink.dataset=SimpleNamespace(case=lambda key:{'id':key,'number':1},reference=lambda key:{'correct_answer_text':'test'})
    monkeypatch.setattr('ama.web_search.threading.Thread.start',lambda self:None)
    report=web.search.start({'case_id':'medthink-test-000001','system':'A prior search prompt.'})
    assert report['config']['system'].startswith('A prior search prompt.')
    assert report['config']['system'].count(TOOL_CONFIDENCE_GUIDANCE)==1
