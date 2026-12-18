"""HTTP transport for Metrics. Each call owns its requests."""

import gzip
import json
import zipfile
import zlib
from functools import wraps
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np

from ._bundle import decode_bundle
from ._dataset import RunError, _validate_id
from ._http import zstd
from ._numeric import DTYPE_TO_NUMPY
from .metrics import _Results, _varying
from .reader import _convert_values, _values_array

_REQUEST_ERRORS = (OSError, HTTPException, ValueError, KeyError, TypeError, EOFError, zlib.error)
if zstd:
    _REQUEST_ERRORS += (zstd.ZstdError,)


def _sample(item, name, dtype, count):
    value = item["value"]
    if item.get("encoding") == "decimal_int":
        value = int(value)
    elif item.get("encoding") == "nonfinite_float":
        value = float(value)
    elif "encoding" in item:
        raise ValueError(f"Unknown value encoding {item['encoding']}")
    storage = item["dtype"]
    source = object if storage == "jsonl" else DTYPE_TO_NUMPY[storage]
    values = _values_array([value], source)
    scalar = _convert_values(name, values, dtype, {"dtype": storage})[0]
    sample = np.uint32(item["step"]), scalar
    return (*sample, item["count"]) if count else sample


def _samples(data, chunk, metrics, dtype, index):
    results, errors = {}, []
    for run in chunk:
        row = data[run]
        if "error" in row:
            errors.append({"run": run, **row["error"]})
            continue
        values = results[run] = {}
        for name in metrics:
            item = row["values"][name]
            if "error" in item:
                code = item["error"]
                message = item.get("message", code)
            else:
                try:
                    values[name] = _sample(item, name, dtype, index is None)
                    continue
                except (TypeError, ValueError, OverflowError) as exc:
                    code, message = "column_read_failed", str(exc)
            errors.append({"run": run, "metric": name,
                           "code": code, "message": message})
    return results, errors


def _check_response(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except (KeyError, TypeError, ValueError, zipfile.BadZipFile, EOFError, zlib.error) as exc:
            raise RunError("request_failed", f"Incompatible metrics response from {self.url}: {exc}") from exc
    return call


class _Remote:
    def __init__(self, url, chunk_size, timeout):
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.query or parsed.fragment or parsed.username is not None:
            raise ValueError("Expected an HTTP(S) API root without credentials, query or fragment")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if timeout is not None and (type(timeout) not in (float, int) or timeout <= 0):
            raise ValueError("timeout must be positive or None")
        self.routed = False
        self.url = url.rstrip("/")
        self.chunk_size = chunk_size
        self.timeout = timeout

    def _request(self, path, body=None, *, binary=False):
        data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
        encoding = "zstd, gzip" if zstd else "gzip"
        request = Request(self.url + path, data, {"Content-Type": "application/json", "Accept-Encoding": encoding})
        try:
            try:
                response = urlopen(request, timeout=self.timeout)
            except HTTPError as exc:
                response = exc
            with response:
                data = response.read()
                encoding = response.headers.get("Content-Encoding")
                if encoding == "zstd" and zstd:
                    data = zstd.decompress(data)
                elif encoding == "gzip":
                    data = gzip.decompress(data)
                elif encoding and encoding != "identity":
                    raise ValueError(f"Unsupported encoding {encoding}")
                if response.status >= 400:
                    error = json.loads(data)["error"]
                    raise RunError(error["code"], error["message"])
                return (data if binary else json.loads(data)), response.headers
        except _REQUEST_ERRORS as exc:
            raise RunError("request_failed", f"{self.url}{path}: {exc}") from exc

    @_check_response
    def runs(self, prefix, include_hidden):
        params = {"include_hidden": int(include_hidden)}
        if prefix is not None:
            _validate_id(prefix)
            params["prefix"] = prefix
        result, _ = self._request("/runs?" + urlencode(params))
        return sorted(result["runs"])

    def refresh(self, prefixes):
        body = {}
        if prefixes is not None:
            from ._discovery import _prefixes

            body["prefixes"] = sorted(_prefixes(prefixes))
        self._request("/refresh", body)

    def _chunks(self, runs, fetch, *args):
        results, errors = _Results(), []
        for i in range(0, len(runs), self.chunk_size):
            chunk = runs[i:i + self.chunk_size]
            try:
                rows, failures, policy = fetch(chunk, *args)
            except RunError as exc:
                if not self.routed:
                    raise
                # Even a request-level run_not_found cannot prove a run is absent.
                # Keep completed chunks and avoid repeating a timeout for each remaining one.
                errors.extend(dict(source=self.url, run=run, code="request_failed", message=str(exc))
                              for run in runs[i:])
                break
            results.update(rows)
            if policy:
                results.hot_tail.update(dict.fromkeys(rows, policy))
            errors.extend(failures)
        return results, errors

    def metadata(self, runs, field="info"):
        return self._chunks(runs, self._metadata, field)

    @_check_response
    def _metadata(self, chunk, field):
        results, errors = {}, []
        data, _ = self._request("/runs/info", {"runs": chunk, "field": field})
        for run in chunk:
            item = data[run]
            if item["ok"]:
                value = item[field]
                if field == "metric_count" and (type(value) is not int or value < 0):
                    raise ValueError("Invalid metric count")
                results[run] = value
            else:
                errors.append({"source": self.url, "run": run, **item["error"]})
        return results, errors, None

    @_check_response
    def what_varies(self, runs):
        if len(runs) > self.chunk_size:
            # A field can be constant within each chunk and differ across chunks.
            configs, errors = self.metadata(runs, "config")
            return _varying(configs), errors
        if not runs:
            return {}, []
        data, _ = self._request("/runs/what_varies", {"runs": runs})
        errors = [{"source": self.url, "run": r, **data["errors"][r]} for r in runs if r in data["errors"]]
        return data["varying"], errors

    def read(self, runs, metrics, dtype, hot_tail, *, index=None, columns=False, table=None):
        options = {"hot_tail": hot_tail}
        selected, errors = runs, []
        if hot_tail == "auto" and len(runs) > self.chunk_size:
            counts, errors = self.metadata(runs, "metric_count")
            options["hot_metric_count"] = sum(counts.values())
            selected = list(counts)
        results, failures = self._chunks(selected, self._read, metrics, dtype, options, index, columns, table)
        if not errors:
            return results, failures
        positions = {run: i for i, run in enumerate(runs)}
        return results, sorted(errors + failures, key=lambda e: positions[e["run"]])

    @_check_response
    def _read(self, chunk, metrics, dtype, options, index, columns, table):
        hot_tail = options["hot_tail"]
        body = {"runs": chunk, **options}
        if columns or table is not None:
            if table is None:
                path = "/plattli/columns/bundle"
                body["columns"] = metrics
            else:
                path = "/runs/table"
                body.update(table, metrics=metrics)
            data, headers = self._request(path, body, binary=True)
            rows, failures = decode_bundle(data, chunk, metrics, dtype, table=table is not None)
        else:
            body.update(metrics=metrics, include_dtype=True, include_count=index is None,
                        index=-1 if index is None else index)
            data, headers = self._request("/runs/values", body)
            rows, failures = _samples(data, chunk, metrics, dtype, index)
        policy = headers.get("X-Plattli-Hot-Tail")
        if policy not in ("include", "exclude") or hot_tail not in ("auto", policy):
            raise ValueError("Missing or inconsistent X-Plattli-Hot-Tail")
        return rows, [{"source": self.url, **error} for error in failures], policy
