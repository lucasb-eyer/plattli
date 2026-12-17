"""Threaded HTTP adapter for the Plättli metrics dispatcher."""

import gzip
import json
import shutil
import socket
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from compression import zstd
except ImportError:
    try:
        import zstandard as zstd
    except ImportError:
        zstd = None


def _compress(payload, accept):
    weights = {}
    for item in accept.lower().split(","):
        name, _, params = item.partition(";")
        try:
            q = float(params.strip().removeprefix("q=")) if params else 1
        except ValueError:
            continue
        if 0 <= q <= 1:
            weights[name.strip()] = q
    wildcard = weights.get("*", 0)
    zstd_q = weights.get("zstd", wildcard) if zstd else 0
    gzip_q = weights.get("gzip", wildcard)
    if zstd_q > 0 and zstd_q >= gzip_q:
        return zstd.compress(payload), "zstd"
    if gzip_q > 0:
        return gzip.compress(payload, compresslevel=6), "gzip"
    return payload, None


class _IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30
    max_body = 8 << 20

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionError, ssl.SSLError):
            self.close_connection = True

    def send_error(self, code, message=None, explain=None):
        # Do not interpret unread body bytes as another request on this socket.
        self.close_connection = True
        error = {"code": "bad_request", "message": message or self.responses[code][0]}
        self._send(code, {"Content-Type": "application/json", "Connection": "close"},
                   json.dumps({"error": error}).encode())

    def _dispatch(self):
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) > 1:
            return self.send_error(400, "Expected one fixed-length request body")
        length = lengths[0] if lengths else "0"
        if not length.isascii() or not length.isdigit():
            return self.send_error(400, "Invalid Content-Length")
        if len(length) > 10 or int(length) > self.max_body:
            return self.send_error(413, "Request body exceeds 8 MiB")
        body = self.rfile.read(int(length))
        if len(body) != int(length):
            return self.send_error(400, "Incomplete request body")

        path, _, query = self.path.partition("?")
        if self.command == "OPTIONS" and self.server.allow_origin:
            prefix = self.server.api.prefix
            if path == prefix or path.startswith(prefix + "/"):
                return self._send(204, {"Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
                                        "Access-Control-Allow-Headers": "Content-Type"}, b"")
        with self.server.api.dispatch(self.command, path, query, body) as response:
            self._send(*response)

    do_GET = do_HEAD = do_POST = do_OPTIONS = _dispatch

    def _send(self, status, headers, payload):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        if self.server.allow_origin:
            self.send_header("Access-Control-Allow-Origin", self.server.allow_origin)
            self.send_header("Access-Control-Expose-Headers", "Link, X-Plattli-Hot-Tail, X-Plattli-Dtype")
        if isinstance(payload, bytes) and status != 204:
            if status == 200 and len(payload) >= 512:
                self.send_header("Vary", "Accept-Encoding")
                payload, encoding = _compress(payload, self.headers.get("Accept-Encoding", ""))
                if encoding:
                    self.send_header("Content-Encoding", encoding)
            self.send_header("Content-Length", str(len(payload)))
        for name, value in headers.items():
            self.send_header(name, str(value))
        self.end_headers()
        if self.command != "HEAD" and status != 204:
            if isinstance(payload, bytes):
                self.wfile.write(payload)
            else:
                shutil.copyfileobj(payload, self.wfile, length=128 << 10)


def make_server(api, host="127.0.0.1", port=0, *, allow_origin=None, tls_context=None):
    """Bind an HTTP server for api. The caller owns the dataset and server."""
    server = (_IPv6Server if ":" in host else ThreadingHTTPServer)((host, port), _Handler)
    server.api = api
    server.allow_origin = allow_origin
    if tls_context:
        # Defer handshakes to request threads so one slow client cannot block accept().
        try:
            server.socket = tls_context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
        except BaseException:
            server.server_close()
            raise
    return server
