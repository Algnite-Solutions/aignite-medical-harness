import pytest

from ama.evaluation.base import BaseEvaluation
from ama.evaluation.grounding import GroundingEvaluation
from ama.trajectory import Trajectory


def test_grounding_has_independent_entry():
    trace = Trajectory(run_id="r", episode_id="e", messages=[], turns=[], decisions=[], events=[])
    evaluation = GroundingEvaluation()
    assert isinstance(evaluation, BaseEvaluation)
    with pytest.raises(NotImplementedError, match="grounding"):
        evaluation.evaluate(trace)
