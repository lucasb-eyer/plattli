"""Ordered ZIP transport for independent columns and step-aligned tables."""

import io
import json
import zipfile

from ._affine import _find_step_sequence
from ._indices import _segments_from_spec, _segments_to_array
from ._numeric import _decode_numeric, _encode_numeric, _numeric_dtype
from ._values import _find_value_sequence, _sequence_array
from .reader import _ManifestStale, _convert_values, _retry_stale_manifest, _values_array
from .writer import JSONL_DTYPE


def _json(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


@_retry_stale_manifest
def column_payload(reader, name, what):
    """Return the storage dtype and expanded bytes for one GET."""
    if what == "indices":
        return "u32", reader.metric_indices(name).tobytes()
    spec = reader._metric_spec(name, allow_hot=True)
    if spec is None or spec["dtype"] == JSONL_DTYPE:
        return JSONL_DTYPE, _json(reader.metric_values(name, dtype="storage").tolist())
    return reader.metric_value_bytes(name)


@_retry_stale_manifest
def _column(reader, name, *, dtype, include_indices):
    # Keep metadata and data under the same Reader retry, including promotions
    # and live sequence heads whose storage dtype differs from the manifest.
    storage = reader._metric_spec(name, allow_hot=True)
    manifest = reader.manifest().get(name, {})
    active = reader.kind == "dir" and reader._run_rows is None
    indices = manifest.get("indices")
    explicit = (active and not reader.exclude_hot) or indices in ("ranges", "indices")
    spec = {"dtype": storage["dtype"] if storage else JSONL_DTYPE,
            "indices": "indices" if explicit else indices}
    sequence = manifest.get("values")
    steps = None
    if active and explicit and include_indices:
        # Compaction can land between separate value/index reads. Capture
        # the common prefix once, even if hot observations are excluded.
        indices, data = reader.metric(name, dtype=dtype)
        steps = indices.tobytes()
        if manifest != reader.manifest().get(name, {}):
            raise _ManifestStale(name)
        if isinstance(sequence, dict) and name not in reader._hot_columns:
            spec["values"] = {**sequence, "count": len(data)}
            values = None
        elif spec["dtype"] == JSONL_DTYPE:
            values = _json(data.tolist())
        else:
            values = _encode_numeric(data, spec["dtype"])
    elif isinstance(sequence, dict) and name not in reader._hot_columns:
        # No hot rows can extend the sequence. Avoid expanding it on the host.
        spec["values"] = {**sequence, "count": reader.rows(name)}
        values = None
    else:
        # In particular, raw i128 columns can pass through without boxing.
        spec["dtype"], values = column_payload(reader, name, "values")
    if include_indices and explicit and steps is None:
        steps = reader.metric_indices(name).tobytes()
    return spec, values, steps


def _table_payload(reader, steps, columns):
    # Alignment may have removed arbitrary rows. Only carry a sequence if
    # it describes the selected data, including any live samples.
    def encode(values, spec):
        if spec.get("dtype", JSONL_DTYPE) == JSONL_DTYPE:
            return JSONL_DTYPE, _json(values.tolist())
        dtype = _numeric_dtype(values)
        if "values" in spec:
            sequence = _find_value_sequence(values, dtype) or _find_step_sequence(steps, values, dtype)
            if sequence:
                return dtype, sequence
        return dtype, _encode_numeric(values, dtype)

    manifest = reader.manifest()
    return (_find_value_sequence(steps, "u32") or steps.tobytes(),
            {name: encode(values, manifest.get(name, {})) for name, values in columns.items()})


def build_bundle(db, runs, metrics, hot_tail, include_indices=True, *, table=None):
    """Write each run as soon as its turn arrives, retaining only descriptors."""
    meta = {}
    output = io.BytesIO()
    resolved = "include" if hot_tail == "auto" else hot_tail

    def member(path, dtype, data):
        if data is None:
            return None
        if isinstance(data, dict):
            return {"dtype": dtype, "values": data}
        archive.writestr(path, data)
        return {"path": path, "dtype": dtype, "bytes": len(data)}

    def consume_table(run, result, problems, policy):
        nonlocal resolved
        resolved = policy or resolved
        if result is None:
            meta[run] = {"ok": False, "error": problems[0]}
            return
        steps, columns = result
        base = f"tables/{len(meta)}"
        meta[run] = {
            "ok": True,
            "steps": member(f"{base}/steps.u32", "u32", steps),
            "columns": {name: member(f"{base}/{i}.{dtype}", dtype, data)
                        for i, (name, (dtype, data)) in enumerate(columns.items())},
        }

    def consume(run, columns, problems, policy):
        nonlocal resolved
        if columns is None:
            error, = problems
            meta[run] = {name: {"ok": False, "error": error} for name in metrics} or {"error": error}
            return
        resolved = policy
        failed = {p["metric"]: {"code": p["code"], "message": p["message"]} for p in problems}
        run_index = len(meta)
        row = meta[run] = {}
        for i, name in enumerate(metrics):
            if name in failed:
                row[name] = {"ok": False, "error": failed[name]}
                continue
            spec, values, steps = columns[name]
            # Run and metric names can both contain slashes.
            base = f"columns/{run_index}/{i}"
            dtype = spec["dtype"]
            row[name] = {"ok": True, "hot_tail": policy, "spec": spec,
                         "values": member(f"{base}.{dtype}", dtype, values)}
            if include_indices:
                row[name]["indices"] = member(f"{base}.indices", "u32", steps)

    with zipfile.ZipFile(output, "w") as archive:
        if table is not None:
            db._tables(runs, metrics, table, "storage", hot_tail, "collect",
                       encode=_table_payload, consume=consume_table)
        else:
            db._metrics(runs, metrics, _column, "storage", "collect", hot_tail, bulk=True,
                        include_indices=include_indices, consume=consume)
        archive.writestr("meta.json", _json(meta))
    return output.getvalue(), resolved


def _read_member(archive, member, dtype):
    data = archive.read(member["path"])
    if member["dtype"] != dtype or member["bytes"] != len(data):
        raise ValueError(f"Invalid column descriptor for {member['path']}")
    if dtype in ("json", JSONL_DTYPE):
        values = json.loads(data)
        if not isinstance(values, list):
            raise ValueError("Expected a JSON array of observations")
        return _values_array(values, object)
    return _decode_numeric(data, dtype)


def _decode_column(archive, name, item, dtype):
    spec = item["spec"]
    if item["values"] is None:
        count = spec["values"]["count"]
    else:
        values = _read_member(archive, item["values"], spec["dtype"])
        count = len(values)
    if spec["indices"] == "indices":
        steps = _read_member(archive, item["indices"], "u32")
    else:
        segments = _segments_from_spec(spec["indices"])
        steps = _segments_to_array(segments, total_count=count)[:count]
    if len(steps) != count:
        raise ValueError(f"Mismatched indices and values for {name}")
    if item["values"] is None:
        values = _sequence_array(spec, indices=steps)
    return steps, _convert_values(name, values, dtype, spec)


def _decode_table(archive, row, metrics, dtype):
    def read(item, steps=None):
        if "values" in item:
            return _sequence_array(item, indices=steps)
        return _read_member(archive, item, item["dtype"])

    if row["steps"]["dtype"] != "u32":
        raise ValueError("Expected uint32 table steps")
    steps = read(row["steps"])
    columns = {}
    for name in metrics:
        item = row["columns"][name]
        values = read(item, steps)
        if len(values) != len(steps):
            raise ValueError(f"Mismatched table steps and values for {name}")
        target = dtype.get(name, "standard") if isinstance(dtype, dict) else dtype
        columns[name] = _convert_values(name, values, target, item)
    return steps, columns


def decode_bundle(data, runs, metrics, dtype, *, table=False):
    """Reconstruct storage arrays before applying the same casts as Reader."""
    results = {}
    failures = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate column bundle members")
        meta = json.loads(archive.read("meta.json"))
        for run in runs:
            row = meta[run]
            if table:
                if not row["ok"]:
                    failures.append({"run": run, **row["error"]})
                    continue
                try:
                    results[run] = _decode_table(archive, row, metrics, dtype)
                except Exception as exc:
                    failures.append({"run": run, "code": "table_read_failed", "message": str(exc)})
                continue
            # Run errors are repeated per requested column on the wire.
            error = row[metrics[0]].get("error") if metrics else row.get("error")
            if error and error["code"] in ("invalid_run_id", "run_not_found", "run_read_failed", "ambiguous_run"):
                failures.append({"run": run, **error})
                continue
            results[run] = {}
            for name in metrics:
                item = row[name]
                if not item["ok"]:
                    failures.append({"run": run, "metric": name, **item["error"]})
                    continue
                try:
                    results[run][name] = _decode_column(archive, name, item, dtype)
                except Exception as exc:
                    failures.append({"run": run, "metric": name, "code": "column_read_failed", "message": str(exc)})
    return results, failures
