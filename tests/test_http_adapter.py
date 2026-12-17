import gzip
import io
import json
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Event, Thread

import pytest

from plattli._http import make_server


@contextmanager
def _connection(api, **options):
    with make_server(api, **options) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        client = HTTPConnection(*server.server_address, timeout=5)
        try:
            yield client
        finally:
            client.close()
            server.shutdown()
            thread.join()


class _API:
    prefix = "/team/api"

    @contextmanager
    def dispatch(self, method, path, query, body):
        yield 200, {"Content-Type": "application/json"}, json.dumps([method, path, query, body.decode()]).encode()


def test_raw_request_target_and_keep_alive():
    with _connection(_API()) as client:
        client.request("POST", "/team/api/a%252Fb?name=a%2Bb", b'{"x":1}')
        response = client.getresponse()
        assert json.load(response) == ["POST", "/team/api/a%252Fb", "name=a%2Bb", '{"x":1}']
        assert response.headers["Cache-Control"] == "no-store"
        sock = client.sock
        client.request("HEAD", "/team/api/health")
        response = client.getresponse()
        assert response.status == 200
        assert response.read() == b""
        assert client.sock is sock and sock is not None


@pytest.mark.parametrize("headers, status", [
    ({"Content-Length": "-1"}, 400),
    ({"Content-Length": str((8 << 20) + 1)}, 413),
    ({"Transfer-Encoding": "chunked"}, 400),
])
def test_invalid_framing_closes_connection(headers, status):
    with _connection(_API()) as client:
        client.request("POST", "/team/api", headers=headers)
        response = client.getresponse()
        assert response.status == status
        assert response.headers["Connection"] == "close"
        assert json.load(response)["error"]["code"] == "bad_request"


def test_disconnect_releases_stream():
    released = Event()

    class API:
        @contextmanager
        def dispatch(self, *args):
            with io.BytesIO(b"x" * (8 << 20)) as stream:
                try:
                    yield 200, {"Content-Length": 8 << 20}, stream
                finally:
                    released.set()

    with _connection(API()) as client:
        client.request("GET", "/api/plattli/files/a")
        response = client.getresponse()
        assert response.read(1) == b"x"
        response.close()
        client.close()
        assert released.wait(timeout=5)


@pytest.mark.parametrize("accept, encoding", [
    ("gzip, zstd;q=0", "gzip"),
    ("gzip;q=0", None),
    ("gzip, zstd;q=0.1", "gzip"),
    ("zstd", "zstd"),
])
def test_compression_negotiation(accept, encoding):
    if encoding == "zstd":
        try:
            from compression.zstd import decompress
        except ImportError:
            decompress = pytest.importorskip("zstandard").decompress
    elif encoding == "gzip":
        decompress = gzip.decompress

    with _connection(_API()) as client:
        body = b"abc" * 1024
        client.request("POST", "/team/api", body, headers={"Accept-Encoding": accept})
        response = client.getresponse()
        assert response.headers["Content-Encoding"] == encoding
        assert response.headers["Vary"] == "Accept-Encoding"
        raw = response.read()
        assert int(response.headers["Content-Length"]) == len(raw)
        assert json.loads(decompress(raw) if encoding else raw)[-1] == body.decode()


def test_cors_requires_opt_in_and_exposes_live_policy():
    origin = "https://plots.example"
    with _connection(_API()) as client:
        client.request("GET", "/team/api", headers={"Origin": origin})
        response = client.getresponse()
        assert "Access-Control-Allow-Origin" not in response.headers
        response.read()

    with _connection(_API(), allow_origin=origin) as client:
        client.request("OPTIONS", "/team/api/runs/info", headers={"Origin": origin})
        response = client.getresponse()
        assert response.status == 204
        assert "Content-Length" not in response.headers
        assert response.headers["Access-Control-Allow-Origin"] == origin
        assert "POST" in response.headers["Access-Control-Allow-Methods"]
        assert response.headers["Access-Control-Allow-Headers"] == "Content-Type"
        assert not response.read()
        client.request("GET", "/team/api", headers={"Origin": "https://other.example"})
        response = client.getresponse()
        assert response.headers["Access-Control-Allow-Origin"] == origin
        assert "X-Plattli-Hot-Tail" in response.headers["Access-Control-Expose-Headers"]
        response.read()
