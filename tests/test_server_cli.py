import json
import shutil
import ssl
import subprocess
from http.client import HTTPConnection, HTTPSConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from plattli._cli import main


@pytest.mark.parametrize("args", [
    ["--tls-cert", "a.pem"],
    ["--tls-key", "a.key"],
    ["--port", "65536"],
    ["--maxdepth", "-1"],
    ["--workers", "0"],
    ["--hot-tail-metric-budget", "-1"],
])
def test_invalid_options(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        main(["--dataset", str(tmp_path), *args])
    assert exc.value.code == 2


@pytest.mark.parametrize("tls", [False, True])
def test_standalone_cli(tmp_path, tls, monkeypatch, capsys):
    for run in ["first/a", "first/excluded", "second/b", "hidden/c"]:
        (tmp_path / run).mkdir(parents=True)
        (tmp_path / run / "plattli.json").write_text("{}")
    args = ["--dataset", str(tmp_path / "first"), "--dataset", str(tmp_path / "second"),
            "--hidden-dataset", str(tmp_path / "hidden"), "--exclude", "excluded",
            "--port", "0", "--prefix", "/team/api"]
    if tls:
        if not shutil.which("openssl"):
            pytest.skip("openssl needed for a temporary TLS certificate")
        cert = str(tmp_path / "cert.pem")
        key = str(tmp_path / "key.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                        "-keyout", key, "-out", cert, "-days", "1", "-subj", "/CN=localhost",
                        "-addext", "subjectAltName=IP:127.0.0.1"], check=True, capture_output=True)
        args.extend(["--tls-cert", cert, "--tls-key", key])

    def probe(server):
        url = f"{'https' if tls else 'http'}://127.0.0.1:{server.server_port}/team/api"
        assert url in capsys.readouterr().out
        if tls:
            client = HTTPSConnection(*server.server_address, timeout=5, context=ssl.create_default_context(cafile=cert))
        else:
            client = HTTPConnection(*server.server_address, timeout=5)
        server.timeout = 5
        # Exercise several requests on one real connection.
        thread = Thread(target=server.handle_request)
        thread.start()
        try:
            client.request("GET", "/team/api/runs?include_hidden=1")
            assert json.load(client.getresponse()) == {
                "runs": ["c", "b", "a"], "hidden_runs": ["c"], "hidden_available": True}
            client.request("HEAD", "/team/api/health")
            response = client.getresponse()
            assert response.status == 204
            assert "Content-Length" not in response.headers
            response.read()
            client.request("GET", "/README.md")
            response = client.getresponse()
            assert response.status == 404
            assert json.load(response)["error"]["code"] == "api_route_not_found"
        finally:
            client.close()
            thread.join()

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", probe)
    main(args)
