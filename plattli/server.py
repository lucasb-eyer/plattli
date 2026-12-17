"""Embeddable HTTP routes for one local Metrics dataset."""

import json
import re
from contextlib import contextmanager
from urllib.parse import parse_qs

import numpy as np

from ._bundle import build_bundle
from ._http import make_server
from ._numeric import DTYPE_TO_NUMPY
from .metrics import RunError, _config, _info, _varying

__all__ = ("MetricsAPI", "make_server")


# Operation names are also used in API discovery and embedding allowlists.
_ROUTES = {
    "health": ("GET", "/health", "Liveness check. GET and HEAD return 204."),
    "runs": ("GET", "/runs", "List run IDs. Filter by path prefix and set include_hidden=1 to include hidden runs."),
    "run_info": ("POST", "/runs/info", "Send runs to read configs, metric names, approximate rows and manifest versions."),
    "run_values": ("POST", "/runs/values", "Send runs and metrics. index defaults to -1. Set include_count=true for a latest sample and its observation count."),
    "column_bundle": ("POST", "/plattli/columns/bundle", "Send runs and columns. Returns a ZIP with meta.json and numbered binary members. include_indices defaults to true."),
    "what_varies": ("POST", "/runs/what_varies", "Send runs to compare top-level config fields across successful reads."),
    "refresh": ("POST", "/refresh", "Refresh visible discovery. Optionally send prefixes to rescan selected subtrees."),
    "drop_runs": ("POST", "/cache/drop-runs", "Recheck the selected runs. Fresh readers retain no cached metadata."),
}


class _RequestError(Exception):
    def __init__(self, message, code="bad_request", status=400):
        super().__init__(message)
        self.code = code
        self.status = status


def _json(value, status=200, **headers):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    return status, {"Content-Type": "application/json", **headers}, data


def _names(body, field):
    values = body.get(field)
    if not isinstance(values, list) or any(not isinstance(n, str) or (field != "runs" and not n) for n in values):
        raise _RequestError(f"{field} must be an array of names.")
    if len(values) != len(set(values)):
        code = "duplicate_run" if field == "runs" else "duplicate_column"
        raise _RequestError(f"{field} must be unique.", code)
    return values


def _error(problem):
    return {"code": problem["code"], "message": problem["message"]}


def _flag(body, name, default=False):
    value = body.get(name, default)
    if not isinstance(value, bool):
        raise _RequestError(f"{name} must be a boolean.")
    return value


_STORAGE = {np.dtype(value): key for key, value in DTYPE_TO_NUMPY.items()}


def _sample(reader, name, *, dtype, index, count, include_dtype):
    if count:
        step, value, size = reader.tail(name, dtype=dtype)
    else:
        step, value = reader.metric(name, idx=index, dtype=dtype)
    sample = {"step": int(step)}
    if count:
        sample["count"] = size
    if include_dtype:
        # JSON numbers and raw i128 both arrive as Python scalars.
        storage = reader.manifest().get(name, {}).get("dtype", "jsonl")
        sample["dtype"] = _STORAGE[value.dtype] if isinstance(value, np.generic) else storage
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and abs(value) >= 2**53:
        value, sample["encoding"] = str(value), "decimal_int"
    elif isinstance(value, float) and not np.isfinite(value):
        value, sample["encoding"] = str(value), "nonfinite_float"
    elif value is not None and not isinstance(value, (int, float)):
        # Isolate malformed structured data before serializing other runs.
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    sample["value"] = value
    return sample


def _values(db, body, runs, policy):
    names = _names(body, "metrics")
    index = body.get("index", -1)
    count = _flag(body, "include_count")
    if type(index) is not int or (count and index != -1):
        raise _RequestError("index must be an integer and include_count requires index=-1.")
    results, errors = db._metrics(runs, names, _sample, "storage", "collect", policy,
                                  index=index, count=count, include_dtype=_flag(body, "include_dtype"))
    rows = {r: {"values": results[r]} if r in results else {} for r in runs}
    for problem in errors:
        row = rows[problem["run"]]
        if "metric" not in problem:
            row["error"] = _error(problem)
        else:
            row["values"][problem["metric"]] = {"error": problem["code"], "message": problem["message"]}
    resolved = next(iter(results.hot_tail.values()), "include" if policy == "auto" else policy)
    return _json(rows, **{"X-Plattli-Hot-Tail": resolved})


class MetricsAPI:
    """Mount selected metrics operations. The host owns and closes the dataset."""

    def __init__(self, db, *, prefix="/api", operations=None):
        if not isinstance(prefix, str) or not re.fullmatch(r"(/[A-Za-z0-9_-]+)+", prefix):
            raise ValueError("Expected an absolute API prefix such as /api")
        self.db = db
        self.prefix = prefix
        self.operations = frozenset(_ROUTES if operations is None else operations)
        unknown = self.operations.difference(_ROUTES)
        if unknown:
            raise ValueError(f"Unknown metrics operations: {sorted(unknown)}")
        self._routes = {path: (name, verb) for name, (verb, path, _) in _ROUTES.items() if name in self.operations}

    def describe(self):
        """Return the enabled links and capabilities for composition by a host."""
        links = {name: self.prefix + path for path, (name, _) in self._routes.items()}
        capabilities = dict.fromkeys(links, True)
        if "run_values" in links:
            capabilities.update(run_value_encodings=True, run_value_count=True)
        if "run_info" in links:
            capabilities["run_info_batch"] = True
        links.update(documentation=self.prefix + "/doc", api_catalog="/.well-known/api-catalog")
        return {"name": "Plättli metrics API", "links": links, "capabilities": capabilities}

    def documentation(self, endpoint=None):
        """Markdown for the enabled routes, optionally restricted to one relative path."""
        pages = [f"## `{verb} {self.prefix}{path}`\n\n{_ROUTES[name][2]}\n"
                 for path, (name, verb) in self._routes.items() if endpoint is None or path == endpoint]
        if endpoint is not None and not pages:
            raise _RequestError("No such API document.", "api_route_not_found", 404)
        return "# Plättli metrics API\n\n" + "\n".join(pages)

    @contextmanager
    def dispatch(self, method, path, query="", body=b""):
        """Yield (status, headers, payload) for a raw path, query string and body bytes.

        Keep the context open through delivery. The payload is bytes or an open
        binary stream. The adapter owns compression and socket errors.
        """
        try:
            response = self._dispatch(method, path, query, body)
        except (RunError, _RequestError) as exc:
            if isinstance(exc, RunError):
                status = {"invalid_run_id": 400, "run_not_found": 404, "ambiguous_run": 409}.get(exc.code, 500)
            else:
                status = exc.status
            response = _json({"error": {"code": exc.code, "message": str(exc)}}, status)
        yield response

    def _dispatch(self, method, path, query, raw):
        if method == "GET" and path == "/.well-known/api-catalog":
            return _json({"linkset": [
                {"anchor": path, "item": [{"href": self.prefix, "type": "application/json"}]},
                {"anchor": self.prefix, "service-doc": [{"href": self.prefix + "/doc", "type": "text/markdown"}]},
            ]}, **{"Content-Type": "application/linkset+json"})
        if method == "GET" and path == "/llms.txt":
            path = self.prefix + "/doc"
        if not (path == self.prefix or path.startswith(self.prefix + "/")):
            raise _RequestError("No such API path.", "api_route_not_found", 404)
        relative = path[len(self.prefix):].removesuffix("/")
        if method == "GET" and not relative:
            return _json(self.describe())
        if method == "GET" and (relative == "/doc" or relative.startswith("/doc/")):
            doc = self.documentation(relative[4:] or None)
            return 200, {"Content-Type": "text/markdown; charset=utf-8"}, doc.encode()
        if relative not in self._routes:
            raise _RequestError("No such API path.", "api_route_not_found", 404)
        name, verb = self._routes[relative]
        if name == "health" and method in ("GET", "HEAD"):
            return 204, {}, b""
        if method != verb:
            raise _RequestError(f"Expected {verb}.", "method_not_allowed", 405)
        if name == "runs":
            params = parse_qs(query, keep_blank_values=True)
            hidden = params.get("include_hidden", ["0"])[0]
            if hidden not in ("0", "1"):
                raise _RequestError("include_hidden must be 0 or 1.")
            return _json(self._listing(params.get("prefix"), hidden == "1"))

        try:
            body = json.loads(raw or b"{}")
        except (ValueError, UnicodeError) as exc:
            raise _RequestError("Invalid JSON request.", "invalid_request") from exc
        if not isinstance(body, dict):
            raise _RequestError("Expected a JSON object.")
        if name == "refresh":
            prefixes = _names(body, "prefixes") if "prefixes" in body else None
            self.db.refresh(prefixes=prefixes)
            return _json(self._listing())
        runs = _names(body, "runs")
        if name in ("run_values", "column_bundle"):
            policy = body.get("hot_tail", "auto" if name == "column_bundle" else "include")
            if policy not in ("auto", "include", "exclude"):
                raise _RequestError("Invalid hot_tail policy.")
            if "hot_metric_count" in body:
                width = body["hot_metric_count"]
                if type(width) is not int or width < 0:
                    raise _RequestError("Expected a non-negative hot_metric_count.")
                if policy == "auto":
                    policy = "exclude" if width > self.db._budget else "include"
            if name == "column_bundle":
                data, resolved = build_bundle(self.db, runs, _names(body, "columns"), policy,
                                              _flag(body, "include_indices", True))
                return 200, {"Content-Type": "application/zip", "X-Plattli-Hot-Tail": resolved}, data
            return _values(self.db, body, runs, policy)
        if name == "drop_runs":
            if not runs:
                raise _RequestError("Expected at least one run.")
            # No metadata cache. Resolve again to prune moved or vanished IDs.
            _, errors = self.db._batch(runs, lambda run, reader: (True, []), "collect")
            for error in errors:
                if error["code"] != "run_not_found":
                    raise RunError(error["code"], error["message"])
            return _json({"dropped": [], "missing": [e["run"] for e in errors]})
        field = "config" if name == "what_varies" else body.get("field", "info")
        if field not in ("info", "config", "metric_count"):
            raise _RequestError("Unknown info field.")

        def describe(run, reader):
            if field == "metric_count":
                return len(reader.manifest()), []
            value, _ = (_config if field == "config" else _info)(run, reader)
            # A malformed config must not make the entire response unencodable.
            json.dumps(value if field == "config" else value["config"], allow_nan=False)
            return value, []

        info, failures = self.db._batch(runs, describe, "collect")
        if name == "what_varies":
            return _json({"varying": _varying(info), "errors": {e["run"]: _error(e) for e in failures}})
        problems = {e["run"]: _error(e) for e in failures}
        return _json({run: {"ok": False, "error": problems[run]} if run in problems
                      else {"ok": True, field: info[run]} for run in runs})

    def _listing(self, prefixes=None, include_hidden=False):
        index = self.db._dataset._index
        visible, all_runs = set(), set()
        for prefix in prefixes or [None]:
            visible.update(self.db.runs(prefix))
            if include_hidden:
                all_runs.update(self.db.runs(prefix, include_hidden=True))
        return {"runs": sorted(visible | all_runs, reverse=True),
                "hidden_runs": sorted(all_runs - visible),
                "hidden_available": bool(index.hidden_roots or index.hides)}
