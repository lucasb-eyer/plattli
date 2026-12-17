import pytest

from plattli.metrics import Metrics


@pytest.fixture
def metrics_factory():
    """Open a client for a test dataset with the given server-side settings."""
    return Metrics
