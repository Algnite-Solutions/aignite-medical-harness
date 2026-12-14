import pytest

from ama.evaluation.base import BaseEvaluation
from ama.evaluation.confidence import ConfidenceEvaluation
from ama.trajectory import Trajectory


def test_confidence_has_independent_entry():
    trace = Trajectory(run_id="r", episode_id="e", messages=[], turns=[], decisions=[], events=[])
    evaluation = ConfidenceEvaluation()
    assert isinstance(evaluation, BaseEvaluation)
    with pytest.raises(NotImplementedError, match="confidence"):
        evaluation.evaluate(trace)
