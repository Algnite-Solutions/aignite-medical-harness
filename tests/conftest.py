"""Common import roots; fixtures are registered at their subsystem scope."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))


def pytest_collection_modifyitems(items):
    import pytest
    from tests.support.conditions import skip_reason
    for item in items:
        reason = skip_reason(item)
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
