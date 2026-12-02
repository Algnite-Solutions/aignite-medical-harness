"""What a sub-agent is told when its submission is rejected, and the limit on one of its model calls."""
import json

import pytest

from ama.research.config import ResearchConfig
from ama.research.session import validate_submission


def submission(**changes):
    value = {"findings": {"site": "right lung"}, "method": "Read the staged image.",
             "limitations": ["One image."], "artifacts": [],
             "claims": [{"claim": "The opacity is in the right lung.", "evidence_ids": ["ev_1"]}]}
    value.update(changes)
    return json.dumps({key: item for key, item in value.items() if item is not None}).encode()


def test_a_rejected_submission_names_what_is_missing_or_unexpected():
    with pytest.raises(ValueError, match="needs exactly the fields artifacts, claims, findings, limitations, method; "
                                         "missing: claims; unexpected: none"):
        validate_submission(submission(claims=None), grounding=True)
    with pytest.raises(ValueError, match="missing: none; unexpected: confidence"):
        validate_submission(submission(confidence="high"), grounding=True)
    # Without grounding claims is not a field of the submission at all.
    with pytest.raises(ValueError, match="fields artifacts, findings, limitations, method; missing: none; unexpected: claims"):
        validate_submission(submission(), grounding=False)
    with pytest.raises(ValueError, match="missing: artifacts, findings, limitations, method; unexpected: none"):
        validate_submission(b"[]", grounding=False)
    assert validate_submission(submission(), grounding=True)["findings"] == {"site": "right lung"}


def test_an_artifact_path_outside_the_workspace_is_named():
    for path in ("/work/result.png", "/input/resources/scan.png", "../elsewhere.png", "work//result.png"):
        with pytest.raises(ValueError, match="artifact path '" + path + "' must be relative to /work, for example 'result.png'"):
            validate_submission(submission(artifacts=[path]), grounding=True)
    assert validate_submission(submission(artifacts=["result.png"]), grounding=True)["artifacts"] == ["result.png"]


def test_one_call_of_the_sub_agent_model_is_limited_by_the_config():
    assert ResearchConfig.model_fields["model_call_seconds"].default == 120
    with pytest.raises(ValueError):
        ResearchConfig(image="synthetic-image", data_class="synthetic", model_call_seconds=0)
