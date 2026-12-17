"""Threaded HTTP adapter for the Plättli metrics dispatcher."""

import json
import shutil
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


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
        except ConnectionError:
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
        with self.server.api.dispatch(self.command, path, query, body) as response:
            self._send(*response)

    do_GET = do_HEAD = do_POST = _dispatch

    def _send(self, status, headers, payload):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        if isinstance(payload, bytes) and status != 204:
            self.send_header("Content-Length", str(len(payload)))
        for name, value in headers.items():
            self.send_header(name, str(value))
        self.end_headers()
        if self.command != "HEAD" and status != 204:
            if isinstance(payload, bytes):
                self.wfile.write(payload)
            else:
                shutil.copyfileobj(payload, self.wfile, length=128 << 10)


def make_server(api, host="127.0.0.1", port=0):
    """Bind an HTTP server for api. The caller owns the dataset and server."""
    server = (_IPv6Server if ":" in host else ThreadingHTTPServer)((host, port), _Handler)
    server.api = api
    return server
