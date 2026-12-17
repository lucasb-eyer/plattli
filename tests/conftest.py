from contextlib import contextmanager
from threading import Thread

import pytest

from plattli.metrics import Metrics


@pytest.fixture(params=["local", "http"])
def metrics_factory(request, metrics_server):
    """Open a client for a test dataset with the given server-side settings."""
    if request.param == "local":
        return Metrics

    @contextmanager
    def remote(*args, **kwargs):
        with metrics_server(*args, **kwargs) as url, Metrics(url) as client:
            yield client

    return remote


@contextmanager
def serve_metrics(*args, **kwargs):
    from plattli.server import MetricsAPI, make_server

    with Metrics(*args, **kwargs) as db, make_server(MetricsAPI(db, prefix="/team/api")) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/team/api"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def metrics_server():
    return serve_metrics
