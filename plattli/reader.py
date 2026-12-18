import json
import math
import os
import sys
import zipfile
from bisect import bisect_right
from collections.abc import Mapping
from functools import wraps
from pathlib import Path

import numpy as np

from ._indices import (
    _segments_count_and_last,
    _segments_from_spec,
    _segments_have_open_tail,
    _segments_to_array,
    _segments_with_counts,
)
from ._numeric import DTYPE_ITEMSIZE, _decode_numeric, _encode_numeric
from ._ranges import _ranges_records
from ._values import _value_sequence, _sequence_array, _sequence_value
from .writer import (
    DTYPE_TO_NUMPY,
    HOT_COMPACTING_FILENAME,
    HOT_FILENAME,
    JSONL_DTYPE,
    _validate_metric_names,
    _value_dtype,
    _validate_metric_name,
)


def _numpy_dtype(dtype):
    if dtype is None:
        raise TypeError("dtype must be 'standard', 'storage', or a NumPy dtype")
    return np.dtype(dtype)


def _convert_values(name, values, dtype, spec=None):
    if isinstance(dtype, str) and dtype == "storage":
        return values
    source = getattr(values, "dtype", np.dtype(object))
    if isinstance(dtype, str) and dtype == "standard":
        if source.kind in "iu":
            if source.kind == "u" and source.itemsize == 8:
                if values.size and int(values.max()) > 0x7FFFFFFFFFFFFFFF:
                    return values.astype(object)
                if source.isnative:
                    return values.view(np.int64)
            elif source.itemsize == 8 and source.isnative:
                return values
            return values.astype(np.int64, copy=False)
        elif source.kind == "f" and source.itemsize < 4:
            target = np.dtype(np.float32)
        else:
            return values
    else:
        target = _numpy_dtype(dtype)
    if source == target:
        return values
    if target.kind in "iu" and not np.can_cast(source, target, casting="safe"):
        if (source.kind == "O" and spec is not None
                and (spec.get("dtype") == "i128" or spec.get("values") == "sequence")):
            values = np.asarray(values, dtype=object)
        elif source.kind not in "biuf":
            raise TypeError(f"cannot convert {source} values to {target} for metric {name}")
        if np.size(values):
            if source.kind == "f":
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite values cannot be converted to {target} for metric {name}")
                if not np.equal(values, np.trunc(values)).all():
                    raise ValueError(f"fractional values cannot be converted to {target} for metric {name}")
            limits = np.iinfo(target)
            # Python ints keep comparisons exact at signed/unsigned 64-bit bounds,
            # where NumPy mixed-type comparisons can round through float64.
            source_limits = np.iinfo(source) if source.kind in "iu" else None
            below = (source_limits is None or source_limits.min < limits.min) and int(values.min()) < limits.min
            above = (source_limits is None or source_limits.max > limits.max) and int(values.max()) > limits.max
            if below or above:
                raise OverflowError(f"values do not fit {target} for metric {name}; request a wider dtype or dtype='storage'")
    if source.kind in "iu" and target.kind in "iu" and source.itemsize == target.itemsize and source.byteorder == target.byteorder:
        # Checked signedness changes preserve the bit pattern. In particular,
        # standard uint64 reads need a bounds scan but no second large buffer.
        return values.view(target)
    if not hasattr(values, "astype"):
        return np.asarray(values).astype(target)[()]
    return values.astype(target, copy=False)


def _values_array(values, dtype):
    if dtype is object:
        # np.asarray expands equal-length JSON lists into extra dimensions.
        return np.fromiter(values, dtype=object, count=len(values))
    return np.asarray(values, dtype=dtype)


def _value_mask(values, start, stop):
    def bound(value, lower):
        if isinstance(value, np.generic):
            value = value.item()
        if values.dtype.kind == "f":
            # Round lower bounds up and upper bounds down to a column value.
            # Compare as Python scalars so even integers above 2**53 stay exact.
            cast = values.dtype.type
            with np.errstate(over="ignore", under="ignore"):
                try:
                    rounded = cast(value)
                except OverflowError:  # Integer outside even float64's range.
                    rounded = cast(np.inf if value > 0 else -np.inf)
                if lower and float(rounded) < value:
                    return np.nextafter(rounded, cast(np.inf))
                if not lower and float(rounded) > value:
                    return np.nextafter(rounded, cast(-np.inf))
                return rounded
        if values.dtype.kind in "iu" and isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    if start is None:
        return values <= bound(stop, lower=False)
    mask = values >= bound(start, lower=True)
    if stop is not None:
        mask &= values <= bound(stop, lower=False)
    return mask


class _UnknownMetric(KeyError):
    def __init__(self, name, run):
        self.name = name
        super().__init__(f"unknown metric {name} in run {run}")


class _ManifestStale(Exception):
    pass


def _retry_stale_manifest(read):
    @wraps(read)
    def retry(self, *args, **kwargs):
        # Promotions and hot compaction can invalidate metadata during a live read;
        # retry instead of exposing transient missing files or incomplete prefixes.
        # Tables still dispatch through metric() overrides, but the outer read owns
        # retries so a changed representation restarts every requested column.
        if self._manifest_retry_active:
            return read(self, *args, **kwargs)
        self._manifest_retry_active = True
        self._range_snapshots = {}
        self._value_snapshots = {}
        self._inline_counts = {}
        try:
            for attempt in range(3):
                try:
                    return read(self, *args, **kwargs)
                except _ManifestStale as exc:
                    # Invalidate even on the last attempt: a partial hot snapshot
                    # must not survive under stale metadata into the next read.
                    self.refresh()
                    if attempt == 2:
                        raise RuntimeError(f"storage metadata kept changing while reading run {self._run_name}; retry the read") from exc
        finally:
            self._manifest_retry_active = False
            self._range_snapshots = {}
            self._value_snapshots = {}
            self._inline_counts = {}
    return retry


def is_run(path):
    kind, _, zf, zip_fh = _resolve_plattli(path)
    if zf is not None:
        _close_plattli_zip(zf, zip_fh)
    return kind is not None

def resolve_run_dir(path):
    target = Path(path).expanduser()
    if not target.is_dir():
        return None
    if (target / "plattli.json").is_file():
        return target.resolve()
    plattli_dir = target / "plattli"
    if (plattli_dir / "plattli.json").is_file():
        return plattli_dir.resolve()
    return None

def is_run_dir(path):
    return resolve_run_dir(path) is not None


def _open_plattli_zip(path):
    """Returns an open (ZipFile, file handle) if path is a plattli zip, else None."""
    try:
        fh = path.open("rb", buffering=4096)
    except OSError:
        return None
    try:
        zf = zipfile.ZipFile(fh)
    except (zipfile.BadZipFile, OSError):
        fh.close()
        return None
    except BaseException:
        fh.close()
        raise
    try:
        zf.getinfo("plattli.json")
    except KeyError:
        _close_plattli_zip(zf, fh)
        return None
    except BaseException:
        _close_plattli_zip(zf, fh)
        raise
    return zf, fh


def _close_plattli_zip(zf, fh):
    try:
        zf.close()
    finally:
        fh.close()


def _resolve_plattli(path):
    target = Path(path).expanduser()

    if target.is_dir():
        zip_path = target / "metrics.plattli"
        if (archive := _open_plattli_zip(zip_path)) is not None:
            zf, fh = archive
            return "zip", zip_path.resolve(), zf, fh
        if (target / "plattli.json").is_file():
            return "dir", target.resolve(), None, None
        if (target / "plattli" / "plattli.json").is_file():
            return "dir", (target / "plattli").resolve(), None, None
    elif (archive := _open_plattli_zip(target)) is not None:
        zf, fh = archive
        return "zip", target.resolve(), zf, fh

    return None, None, None, None


def _run_name_for_root(root, kind):
    if kind == "zip":
        if root.name == "metrics.plattli":
            return root.parent.name
        if root.suffix == ".plattli":
            return root.stem
        return root.name
    if root.name == "plattli":
        return root.parent.name
    return root.name


class Reader:
    """Use one Reader per thread, or synchronize access to its mutable caches."""

    def __init__(self, path, kind=None, exclude_hot=False):
        if not isinstance(exclude_hot, bool):
            raise TypeError("exclude_hot must be a boolean")
        if kind is None:
            kind, root, zf, zip_fh = _resolve_plattli(path)
            if kind is None:
                raise FileNotFoundError(f"not a plattli run: {path}")
        elif kind == "dir":
            root = Path(path).expanduser().absolute()
            zf = zip_fh = None
        elif kind == "zip":
            root = Path(path).expanduser().absolute()
            if (archive := _open_plattli_zip(root)) is None:
                raise FileNotFoundError(f"not a plattli archive: {path}")
            zf, zip_fh = archive
        else:
            raise ValueError(f"invalid reader kind: {kind}")
        self._zip = zf
        self._zip_fh = zip_fh
        try:
            self.kind = kind
            self.root = root
            self.exclude_hot = exclude_hot
            self._run_name = _run_name_for_root(root, kind)
            self._manifest = None
            self._config = None
            self._run_rows = None
            self._when_exported = None
            self._hot_columns = None
            self._hot_has_file = None
            self._rows_cache = {}
            self._jsonl_cache = {}
            self._manifest_retry_active = False
            self._range_snapshots = {}
            self._value_snapshots = {}
            self._inline_counts = {}
            self._inline_manifest = None
        except BaseException:
            self.close()
            raise

    def refresh(self):
        """Drop cached metadata (manifest, config, hot rows, row counts, parsed jsonl)
        so subsequent reads pick up data written since. Zip readers are immutable
        snapshots, so refreshing them is unnecessary."""
        self._manifest = None
        self._config = None
        self._run_rows = None
        self._when_exported = None
        self._hot_columns = None
        self._hot_has_file = None
        self._rows_cache = {}
        self._jsonl_cache = {}
        self._range_snapshots = {}
        self._value_snapshots = {}
        self._inline_counts = {}
        self._inline_manifest = None

    def close(self):
        if self._zip is not None:
            zf = self._zip
            fh = self._zip_fh
            self._zip = None
            self._zip_fh = None
            _close_plattli_zip(zf, fh)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read_text(self, name):
        if self.kind == "zip":
            return self._zip.read(name).decode("utf-8")
        return (self.root / name).read_text(encoding="utf-8")

    def _read_bytes(self, name):
        if self.kind == "zip":
            return self._zip.read(name)
        return (self.root / name).read_bytes()

    def _parse_jsonl_bytes(self, data):
        lines = data.splitlines()
        entries = []
        for idx, line in enumerate(lines):
            try:
                entries.append(json.loads(line.decode("utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                if idx == len(lines) - 1:
                    break
                raise
        return entries

    def _read_live_jsonl(self, path):
        for attempt in range(3):
            try:
                return self._parse_jsonl_bytes(path.read_bytes())
            except (json.JSONDecodeError, UnicodeDecodeError):
                if attempt == 2:
                    raise

    def _read_zip_slice(self, name, offset, size):
        info = self._zip.getinfo(name)
        with self._zip.open(info) as fh:
            if (sys.version_info < (3, 12) and offset and info.compress_type == zipfile.ZIP_STORED
                    and offset + size <= info.compress_size == info.file_size):
                # On 3.11 open() leaves our handle at the payload and
                # ZipExtFile.seek() would read the entire prefix.
                self._zip_fh.seek(offset, os.SEEK_CUR)
                data = self._zip_fh.read(size)
            else:
                if offset:
                    fh.seek(offset)
                data = fh.read(size)
        if len(data) != size:
            raise zipfile.BadZipFile(f"short read of {name} in run {self._run_name}")
        return data

    def _zip_member_size(self, name):
        return self._zip.getinfo(name).file_size

    def _trim_size(self, size, unit):
        if size <= 0:
            return 0
        return size - (size % unit)

    @staticmethod
    def _selector_kind(start=None, stop=None, istart=None, istop=None, vstart=None, vstop=None):
        kinds = []
        if start is not None or stop is not None:
            kinds.append("step")
        if istart is not None or istop is not None:
            kinds.append("position")
        if vstart is not None or vstop is not None:
            kinds.append("value")
        if len(kinds) > 1:
            raise ValueError("Use only one range selector: start/stop, istart/istop, or vstart/vstop.")
        return kinds[0] if kinds else None

    def _position_slice(self, count, istart, istop):
        istart = 0 if istart is None else int(istart)
        istop = count if istop is None else int(istop)
        if istart < 0:  # Negative positions count from the end, like Python slices.
            istart = max(count + istart, 0)
        if istop < 0:
            istop = max(count + istop, 0)
        istart = min(istart, count)
        istop = min(max(istop, istart), count)
        return [(istart, istop)] if istart < istop else []

    def _ceil_div(self, value, step):
        return -(-value // step)

    def _range_snapshot(self, name, spec):
        if name not in self._range_snapshots:
            # Freeze values first: an older open head must never describe newer
            # values written after its cadence changed. Reuse this snapshot for
            # counts, selection, values, and hot-tail alignment throughout the read.
            count = self._values_count(name, spec)
            try:
                records = _ranges_records(self._read_bytes(f"{name}.ranges"), count)
            except (FileNotFoundError, KeyError):
                self._check_storage_metadata((name,))
                raise FileNotFoundError(f"missing ranges file for {name} in run {self._run_name}") from None
            except ValueError as exc:
                raise ValueError(f"{exc} (metric {name}, run {self._run_name})") from exc
            self._range_snapshots[name] = (min(count, int(records[-1]["end_row"])) if len(records) else 0, records)
        return self._range_snapshots[name]

    def _inline_count(self, name, indices_spec):
        if name not in self._inline_counts:
            count = self._values_count(name, self._manifest[name])
            if self.kind == "dir" and "values" not in self._manifest[name]:
                # An inline open tail can become a closed prefix or spill to a
                # sidecar while values grow. Check metadata after capturing count.
                # Reuse unchanged manifests across columns without reparsing JSON.
                latest = self._read_manifest(reuse=True).get(name, {})
                if (latest.get("indices") != indices_spec
                        or latest.get("dtype") != self._manifest[name].get("dtype")
                        or latest.get("values") != self._manifest[name].get("values")):
                    raise _ManifestStale(name)
            self._inline_counts[name] = count
        return self._inline_counts[name]

    def _read_manifest(self, *, reuse=False):
        if self.kind == "zip":
            return json.loads(self._read_text("plattli.json"))
        # Always reopen for close-to-open consistency on network filesystems.
        # Only inline count checks can reuse a previous parse. The initial read
        # and storage transition checks still read the manifest unconditionally.
        with (self.root / "plattli.json").open("rb") as fh:
            info = os.fstat(fh.fileno())
            stamp = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
            if not reuse or self._inline_manifest is None or self._inline_manifest[0] != stamp:
                self._inline_manifest = stamp, json.load(fh)
        return self._inline_manifest[1]

    def _range_step(self, records, row):
        idx = int(np.searchsorted(records["end_row"], row, side="right"))
        first = int(records[idx - 1]["end_row"]) if idx else 0
        return int(records[idx]["start"]) + (row - first) * int(records[idx]["step"])

    def _range_position(self, records, value, inclusive):
        idx = max(0, int(np.searchsorted(records["start"], value, side="right")) - 1)
        first = int(records[idx - 1]["end_row"]) if idx else 0
        start, step, end = (int(records[idx][field]) for field in ("start", "step", "end_row"))
        local = (value - start) // step + 1 if inclusive else self._ceil_div(value - start, step)
        return min(end, first + max(0, local))

    def _range_indices_chunks(self, records, chunks):
        pieces = []
        for lo, hi in chunks:
            first = int(np.searchsorted(records["end_row"], lo, side="right"))
            last = int(np.searchsorted(records["end_row"], hi, side="left")) + 1
            selected = records[first:last]
            offsets = np.empty(len(selected) + 1, dtype=np.uint64)
            offsets[0] = records[first - 1]["end_row"] if first else 0
            offsets[1:] = selected["end_row"]
            counts = np.diff(offsets).astype(np.intp)
            counts[0] -= lo - int(offsets[0])
            counts[-1] -= int(offsets[-1]) - hi
            indices = np.repeat(selected["step"], counts)
            indices *= np.arange(lo, hi, dtype=np.uint32)
            # Arithmetic modulo 2**32 avoids a uint64 array per output sample;
            # validation already guarantees every resulting step fits uint32.
            indices += np.repeat(selected["start"] - offsets[:-1].astype(np.uint32) * selected["step"], counts)
            pieces.append(indices)
        return self._concat(pieces, np.uint32)

    def _read_indices_file(self, name, count):
        if self.kind == "zip":
            data = self._read_zip_slice(f"{name}.indices", 0, count * 4)
            data = data[:self._trim_size(len(data), 4)]
            if not data:
                return np.asarray([], dtype=np.uint32)
            return np.frombuffer(data, dtype=np.uint32)
        path = self.root / f"{name}.indices"
        try:
            with path.open("rb") as fh:
                data = fh.read(count * 4)
        except FileNotFoundError:
            self._check_storage_metadata((name,))
            if self._missing_columnar_is_empty():
                return np.asarray([], dtype=np.uint32)
            raise FileNotFoundError(f"missing indices file for {name} in run {self._run_name}")
        data = data[:self._trim_size(len(data), 4)]
        if not data:
            return np.asarray([], dtype=np.uint32)
        return np.frombuffer(data, dtype=np.uint32)

    def _step_chunks_for_spec(self, name, indices_spec, start, stop, count):
        # Step bounds are inclusive. Use Python ints before subtracting a
        # segment start to avoid uint32 wraparound and float rounding.
        if indices_spec != "indices":
            start = math.ceil(start) if start is not None else None
            stop = math.floor(stop) if stop is not None else None
        if start is not None and stop is not None and start > stop:
            return []
        if indices_spec == "ranges":
            _, records = self._range_snapshot(name, self._manifest[name])
            if not count:
                return []
            left = 0 if start is None else min(count, self._range_position(records, start, False))
            right = count if stop is None else min(count, self._range_position(records, stop, True))
            return [(left, right)] if left < right else []
        if isinstance(indices_spec, (list, dict)):
            chunks = []
            offset = 0
            try:
                segments = _segments_from_spec(indices_spec)
                counted = _segments_with_counts(segments, total_count=count if _segments_have_open_tail(segments) else None)
                for seg_start, raw_count, seg_step, _ in counted:
                    seg_count = min(raw_count, max(0, count - offset))
                    if seg_count <= 0:
                        break
                    left = 0 if start is None else self._ceil_div(start - seg_start, seg_step)
                    right = seg_count if stop is None else (stop - seg_start) // seg_step + 1
                    left = min(max(left, 0), seg_count)
                    right = min(max(right, 0), seg_count)
                    if left < right:
                        # Gaps in steps do not imply gaps in stored values.
                        if chunks and chunks[-1][1] == offset + left:
                            chunks[-1] = (chunks[-1][0], offset + right)
                        else:
                            chunks.append((offset + left, offset + right))
                    offset += seg_count
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{exc} (metric {name}, run {self._run_name})") from exc
            return chunks
        if indices_spec == "indices":
            indices = self._read_indices_file(name, count)
            left = 0 if start is None else int(np.searchsorted(indices, start, side="left"))
            right = len(indices) if stop is None else int(np.searchsorted(indices, stop, side="right"))
            return [(left, right)] if left < right else []
        raise RuntimeError(f"invalid indices spec: {indices_spec}")

    def _metric_count(self, name, spec):
        if spec is None:
            return 0
        if spec.get("indices") == "ranges":
            return self._range_snapshot(name, spec)[0]
        indices_count, _ = self._indices_count_and_last(name, spec.get("indices"))
        if indices_count == 0:
            return 0
        return min(indices_count, self._values_count(name, spec))

    def _read_indices_slice(self, name, offset, count):
        if count <= 0:
            return np.asarray([], dtype=np.uint32)
        if self.kind == "zip":
            data = self._read_zip_slice(f"{name}.indices", offset * 4, count * 4)
        else:
            path = self.root / f"{name}.indices"
            try:
                with path.open("rb") as fh:
                    fh.seek(offset * 4)
                    data = fh.read(count * 4)
            except FileNotFoundError:
                self._check_storage_metadata((name,))
                if self._missing_columnar_is_empty():
                    return np.asarray([], dtype=np.uint32)
                raise FileNotFoundError(f"missing indices file for {name} in run {self._run_name}")
        data = data[:self._trim_size(len(data), 4)]
        if not data:
            return np.asarray([], dtype=np.uint32)
        return np.frombuffer(data, dtype=np.uint32)

    def _read_value_slice(self, name, spec, offset, count):
        if spec.get("values") == "sequence":
            spec = self._value_snapshot(name, spec)
        if "values" in spec:
            if spec["values"].get("on") == "step":
                indices = self._columnar_indices_chunks(name, spec, [(offset, offset + count)] if count else [])
                return _sequence_array(spec, offset=offset, count=count, indices=indices)
            return _sequence_array(spec, offset=offset, count=count)
        dtype = spec.get("dtype")
        if count <= 0:
            if dtype == JSONL_DTYPE:
                return np.asarray([], dtype=object)
            if dtype not in DTYPE_TO_NUMPY:
                raise ValueError(f"unsupported dtype for {name} in run {self._run_name}: {dtype}")
            return np.asarray([], dtype=_value_dtype(dtype))
        if dtype == JSONL_DTYPE:
            # offset+count never exceeds the metric count, so slice the cached list directly.
            return _values_array(self._read_jsonl_values(name)[offset:offset + count], object)
        if dtype not in DTYPE_TO_NUMPY:
            raise ValueError(f"unsupported dtype for {name} in run {self._run_name}: {dtype}")
        return _decode_numeric(self._read_numeric_bytes(name, dtype, offset, count), dtype)

    def _read_numeric_bytes(self, name, dtype, offset, count):
        if count <= 0:
            return b""
        itemsize = DTYPE_ITEMSIZE[dtype]
        if self.kind == "zip":
            data = self._read_zip_slice(f"{name}.{dtype}", offset * itemsize, count * itemsize)
        else:
            path = self.root / f"{name}.{dtype}"
            try:
                with path.open("rb") as fh:
                    fh.seek(offset * itemsize)
                    data = fh.read(count * itemsize)
            except FileNotFoundError:
                self._check_storage_metadata((name,))
                if self._missing_columnar_is_empty():
                    return b""
                raise FileNotFoundError(f"missing values file for {name} in run {self._run_name}")
        return data[:self._trim_size(len(data), itemsize)]

    def _concat(self, pieces, dtype):
        pieces = [piece for piece in pieces if len(piece)]
        if not pieces:
            return np.asarray([], dtype=dtype)
        if len(pieces) == 1:
            return pieces[0]
        return np.concatenate(pieces)

    def _indices_chunks_from_segments(self, indices_spec, chunks):
        segments = _segments_from_spec(indices_spec)
        total_count = max((stop for _, stop in chunks), default=0) if _segments_have_open_tail(segments) else None
        pieces = []
        for chunk_start, chunk_stop in chunks:
            offset = 0
            for start, count, step, _ in _segments_with_counts(segments, total_count=total_count):
                left = max(chunk_start - offset, 0)
                right = min(chunk_stop - offset, count)
                if left < right:
                    pieces.append(np.arange(start + left * step, start + right * step, step, dtype=np.uint32))
                offset += count
                if offset >= chunk_stop:
                    break
        return self._concat(pieces, np.uint32)

    def _columnar_indices_chunks(self, name, spec, chunks):
        if spec is None:
            return np.asarray([], dtype=np.uint32)
        indices_spec = spec.get("indices")
        if indices_spec == "ranges":
            return self._range_indices_chunks(self._range_snapshot(name, spec)[1], chunks)
        if isinstance(indices_spec, (list, dict)):
            return self._indices_chunks_from_segments(indices_spec, chunks)
        if indices_spec == "indices":
            return self._concat(
                [self._read_indices_slice(name, start, stop - start) for start, stop in chunks],
                np.uint32,
            )
        raise RuntimeError(f"invalid indices spec for {name} in run {self._run_name}: {indices_spec}")

    def _columnar_values_chunks(self, name, spec, chunks):
        dtype = spec.get("dtype")
        return self._concat(
            [self._read_value_slice(name, spec, start, stop - start) for start, stop in chunks],
            object if dtype == JSONL_DTYPE else _value_dtype(dtype),
        )

    def _monotonic_value_chunks(self, name, spec, vstart, vstop, count):
        if count <= 0:
            return []
        if isinstance(vstart, np.generic):
            vstart = vstart.item()
        if isinstance(vstop, np.generic):
            vstop = vstop.item()
        if vstart is not None and vstop is not None and vstart > vstop:
            return []
        sequence = spec.get("values")
        if sequence is not None:
            if sequence.get("on") == "step":
                direction = "dec" if sequence["step"] < 0 else "inc"
                if spec.get("indices") == "indices" and self.kind == "dir":
                    try:
                        fh = (self.root / f"{name}.indices").open("rb")
                    except FileNotFoundError:
                        self._check_storage_metadata((name,))
                        raise
                    with fh:
                        def value_at(pos):
                            fh.seek(pos * 4)
                            index = int(np.frombuffer(fh.read(4), dtype=np.uint32)[0])
                            return sequence["start"] + index * sequence["step"]
                        return self._monotonic_chunks(value_at, direction, vstart, vstop, count)
                return self._monotonic_chunks(
                    lambda pos: _sequence_value(spec, pos, indices=self._columnar_indices_chunks(name, spec, [(pos, pos + 1)])),
                    direction, vstart, vstop, count,
                )
            return self._monotonic_chunks(
                lambda pos: _sequence_value(spec, pos),
                "dec" if sequence["step"] < 0 else "inc", vstart, vstop, count,
            )
        if self.kind != "dir":
            return None
        dtype = spec.get("dtype")
        if dtype not in DTYPE_TO_NUMPY:
            return None
        direction = spec.get("monotonic")
        if direction not in ("inc", "dec"):
            return None

        path = self.root / f"{name}.{dtype}"
        itemsize = DTYPE_ITEMSIZE[dtype]
        try:
            fh = path.open("rb")
        except FileNotFoundError:
            self._check_storage_metadata((name,))
            raise
        with fh:
            def value_at(pos):
                fh.seek(pos * itemsize)
                return _decode_numeric(fh.read(itemsize), dtype)[0]
            return self._monotonic_chunks(value_at, direction, vstart, vstop, count)

    def _monotonic_chunks(self, value_at, direction, vstart, vstop, count):
        def first_true(pred):
            lo, hi = 0, count
            while lo < hi:
                mid = (lo + hi) // 2
                # Compare Python scalars. NumPy 1.23/1.24 can round u64
                # through float, and NumPy 2 can narrow a bound to f32.
                value = value_at(mid)
                if pred(value.item() if isinstance(value, np.generic) else value):
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        if direction == "inc":
            left = 0 if vstart is None else first_true(lambda value: value >= vstart)
            right = count if vstop is None else first_true(lambda value: value > vstop)
        else:
            left = 0 if vstop is None else first_true(lambda value: value <= vstop)
            right = count if vstart is None else first_true(lambda value: value < vstart)
        return [(left, right)] if left < right else []

    def _metric_select(self, name, start, stop, istart, istop, vstart, vstop, want_indices=True, want_values=True):
        """Selector read as (indices, values): chunked columnar read plus in-memory hot tail.

        Returns None when the selector cannot be resolved to chunks (non-monotonic value
        selector); the caller then falls back to a full read + filter."""
        spec = self._metric_spec(name, allow_hot=True)
        # Freeze the readable columnar prefix before filtering the overlapping hot tail.
        count = self._metric_count(name, spec)
        hot_steps, hot_values = self._hot_tail(name, spec, count)
        kind = self._selector_kind(start, stop, istart, istop, vstart, vstop)
        if kind == "position":
            hot_keep = slice(0, 0)
            chunks = []
            for lo, hi in self._position_slice(count + len(hot_values), istart, istop):
                if lo < count:
                    chunks.append((lo, min(hi, count)))
                hot_keep = slice(max(lo - count, 0), max(hi - count, 0))
        elif kind == "step":
            chunks = self._step_chunks_for_spec(name, spec.get("indices"), start, stop, count) if spec is not None else []
            hot_keep = np.ones(len(hot_steps), dtype=bool)
            if start is not None:
                hot_keep &= hot_steps >= start
            if stop is not None:
                hot_keep &= hot_steps <= stop
        else:
            if spec is None or spec["dtype"] == JSONL_DTYPE:
                return None
            chunks = self._monotonic_value_chunks(name, spec, vstart, vstop, count)
            if chunks is None:
                return None
            hot_arr = np.asarray(hot_values, dtype=_value_dtype(spec["dtype"]))
            hot_keep = _value_mask(hot_arr, vstart, vstop)

        indices = values = None
        if want_indices:
            col = self._columnar_indices_chunks(name, spec, chunks) if spec is not None else np.asarray([], dtype=np.uint32)
            indices = self._concat([col, hot_steps[hot_keep]], np.uint32)
        if want_values:
            np_dtype = object if spec is None or spec.get("dtype") == JSONL_DTYPE else _value_dtype(spec["dtype"])
            col = self._columnar_values_chunks(name, spec, chunks) if spec is not None else np.asarray([], dtype=np_dtype)
            if isinstance(hot_keep, slice):
                hot_sel = hot_values[hot_keep]
            else:
                hot_sel = [value for value, keep in zip(hot_values, hot_keep) if keep]
            values = self._concat([col, _values_array(hot_sel, np_dtype)], np_dtype)
        if indices is not None and values is not None:
            count = min(len(indices), len(values))
            indices = indices[:count]
            values = values[:count]
        return indices, values

    def _apply_selector(self, indices, values, start, stop, istart, istop, vstart, vstop):
        kind = self._selector_kind(start, stop, istart, istop, vstart, vstop)
        if kind is None:
            return indices, values
        if kind == "position":
            chunks = self._position_slice(len(values), istart, istop)
            if not chunks:
                return indices[:0], values[:0]
            start, stop = chunks[0]
            return indices[start:stop], values[start:stop]
        if kind == "step":
            mask = np.ones(len(indices), dtype=bool)
            if start is not None:
                mask &= indices >= start
            if stop is not None:
                mask &= indices <= stop
            return indices[mask], values[mask]
        mask = _value_mask(values, vstart, vstop)
        return indices[mask], values[mask]

    def _read_jsonl_values(self, name):
        if (values := self._jsonl_cache.get(name)) is not None:
            return values
        values = self._parse_jsonl_values(name)
        self._jsonl_cache[name] = values
        return values

    def _parse_jsonl_values(self, name):
        if self.kind == "zip":
            return self._parse_jsonl_bytes(self._read_bytes(f"{name}.jsonl"))
        else:
            path = self.root / f"{name}.jsonl"
            try:
                return self._read_live_jsonl(path)
            except FileNotFoundError:
                if self._missing_columnar_is_empty():
                    return []
                raise FileNotFoundError(f"missing values file for {name} in run {self._run_name}")

    def _indices_count_and_last(self, name, indices_spec):
        if name in self._value_snapshots:
            # A live sequence captured its explicit index tail before reading the head.
            return self._value_snapshots[name][1]
        if indices_spec == "ranges":
            count, records = self._range_snapshot(name, self._manifest[name])
            return count, self._range_step(records, count - 1) if count else None
        if isinstance(indices_spec, (list, dict)):
            try:
                segments = _segments_from_spec(indices_spec)
                total_count = self._inline_count(name, indices_spec) if _segments_have_open_tail(segments) else None
                return _segments_count_and_last(segments, total_count=total_count)
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{exc} (metric {name}, run {self._run_name})") from exc
        if indices_spec == "indices":
            if self.kind == "zip":
                valid = self._trim_size(self._zip_member_size(f"{name}.indices"), 4)
                count = valid // 4
                if count == 0:
                    return 0, None
                last = int(np.frombuffer(self._read_zip_slice(f"{name}.indices", valid - 4, 4), dtype=np.uint32)[0])
                return count, last
            path = self.root / f"{name}.indices"
            try:
                with path.open("rb") as fh:
                    fh.seek(0, 2)
                    valid = self._trim_size(fh.tell(), 4)
                    count = valid // 4
                    if count == 0:
                        return 0, None
                    fh.seek(valid - 4)
                    last = int(np.frombuffer(fh.read(4), dtype=np.uint32)[0])
            except FileNotFoundError:
                self._check_storage_metadata((name,))
                if self._missing_columnar_is_empty():
                    return 0, None
                raise FileNotFoundError(f"missing indices file for {name} in run {self._run_name}")
            return count, last
        raise RuntimeError(f"invalid indices spec for {name} in run {self._run_name}: {indices_spec}")

    def _values_count(self, name, spec):
        # The inline tail already sampled the value file in this read.
        if name in self._inline_counts:
            return self._inline_counts[name]
        if spec.get("values") == "sequence":
            spec = self._value_snapshot(name, spec)
        sequence = spec.get("values")
        if sequence is not None:
            return sequence["count"]
        dtype = spec.get("dtype")
        if dtype == JSONL_DTYPE:
            return len(self._read_jsonl_values(name))
        if dtype not in DTYPE_TO_NUMPY:
            raise ValueError(f"unsupported dtype for {name} in run {self._run_name}: {dtype}")
        itemsize = DTYPE_ITEMSIZE[dtype]
        if self.kind == "zip":
            return self._trim_size(self._zip_member_size(f"{name}.{dtype}"), itemsize) // itemsize
        path = self.root / f"{name}.{dtype}"
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            self._check_storage_metadata((name,))
            if self._missing_columnar_is_empty():
                return 0
            raise FileNotFoundError(f"missing values file for {name} in run {self._run_name}")
        valid = self._trim_size(size, itemsize)
        return valid // itemsize

    def _ensure_manifest(self):
        if self._manifest is not None:
            return
        manifest = self._read_manifest()
        self._run_rows = manifest.pop("run_rows", None)
        self._when_exported = manifest.pop("when_exported", None)
        _validate_metric_names(manifest, self._run_name)
        for spec in manifest.values():
            if spec.get("values") != "sequence":
                _value_sequence(spec)
        self._manifest = manifest

    def _value_snapshot(self, name, spec):
        if name not in self._value_snapshots:
            if spec.get("indices") != "indices":
                raise ValueError(f"live value sequences require explicit indices for {name}")
            count, last_step = self._indices_count_and_last(name, "indices")
            try:
                payload = json.loads(self._read_text(f"{name}.values"))
            except (FileNotFoundError, KeyError):
                self._check_storage_metadata((name,))
                raise FileNotFoundError(f"missing value sequence file for {name} in run {self._run_name}") from None
            if not isinstance(payload, dict) or set(payload) != {"dtype", "values"} or not isinstance(payload["values"], dict):
                raise ValueError(f"invalid value sequence file for {name} in run {self._run_name}")
            sequence = payload["values"]
            resolved = {**spec, **payload, "values": {**sequence, "count": min(count, sequence.get("count", count))}}
            _value_sequence(resolved)
            self._value_snapshots[name] = resolved, (count, last_step)
        return self._value_snapshots[name][0]

    def _check_storage_metadata(self, names):
        """Only probe after missing numeric storage or loading a fresh hot snapshot.

        A writer publishes its replacement before retiring the old dtype file. The
        caller must restart the complete read if its cached representation changed.
        An empty index spec can also become obsolete when hot rows move to columns.
        Ordinary appended rows still follow the explicit refresh() contract.
        """
        latest = self._read_manifest()
        for name in names:
            spec = latest.get(name)
            cached = self._manifest.get(name, {})
            indices = spec.get("indices") if spec is not None else None
            cached_indices = cached.get("indices")
            if spec is not None and (
                spec.get("dtype") != cached.get("dtype")
                or spec.get("values") != cached.get("values")
                or (indices if isinstance(indices, str) else "inline") != (cached_indices if isinstance(cached_indices, str) else "inline")
                or (cached_indices == [] and indices != [])
            ):
                raise _ManifestStale(name)

    def _ensure_hot(self):
        if self._hot_columns is not None:
            return self._hot_has_file
        self._ensure_manifest()
        # Writers remove their hot logs before publishing finalized row metadata.
        if self.exclude_hot or self.kind != "dir" or self._run_rows is not None:
            self._hot_columns = {}
            self._hot_has_file = False
            return False
        # Publish only a complete snapshot. A failed read must not leave an
        # empty or partial hot tail for the next metric on the same reader.
        columns = {}
        has_file = False
        rows = {}

        def merge_file(filename):
            hot_path = self.root / filename
            try:
                entries = self._read_live_jsonl(hot_path)
            except FileNotFoundError:
                return False  # A completed compaction may unlink its transient file here.
            for row in entries:
                try:
                    step = int(row["step"])
                except KeyError as exc:
                    raise ValueError(f"Missing step in {hot_path}") from exc
                rows.setdefault(step, row)  # The active log wins on overlap.
            return True

        # Capture active rows before rotation can move them to the compacting log.
        # If compaction retires either snapshot, the later column read covers it.
        for filename in (HOT_FILENAME, HOT_COMPACTING_FILENAME):
            has_file |= merge_file(filename)
        for step, row in sorted(rows.items()):
            for name, value in row.items():
                if name == "step":
                    continue
                col = columns.get(name)
                if col is None:
                    _validate_metric_name(name, self._run_name)
                    col = {"indices": [], "values": []}
                    columns[name] = col
                col["indices"].append(step)
                col["values"].append(value)
        names = list(columns)
        names.extend(name for name, spec in self._manifest.items()
                     if spec.get("indices") == [] and name not in columns)
        if names:
            # Hot-only columns have no missing old file to reveal a promotion. They
            # can also disappear from the hot snapshot after moving into columns,
            # leaving a stale empty index spec even when no hot files remain.
            self._check_storage_metadata(names)
        self._hot_columns = columns
        self._hot_has_file = has_file
        return self._hot_has_file

    def _missing_columnar_is_empty(self):
        """Only a live manifest may precede the first compacted values."""
        return self._run_rows is None and (self.exclude_hot or self._ensure_hot())

    def _metric_spec(self, name, allow_hot=False):
        self._ensure_manifest()
        if allow_hot:
            # Capture rows before reading columns: compaction appends the columnar
            # data before retiring its hot log, so this order keeps their union.
            self._ensure_hot()
        if name in self._manifest:
            spec = self._manifest[name]
            return self._value_snapshot(name, spec) if spec.get("values") == "sequence" else spec
        if allow_hot:
            if name in self._hot_columns:
                return None
        raise _UnknownMetric(name, self._run_name)

    def config(self):
        if self._config is None:
            try:
                payload = self._read_text("config.json")
            except FileNotFoundError:
                link = self.root / "config.json"
                if self.kind != "dir" or self.root.name != "plattli" or not link.is_symlink():
                    raise
                payload = (self.root.parent / "config.json").read_text(encoding="utf-8")
            self._config = json.loads(payload)
        return self._config

    def when_exported(self):
        self._ensure_manifest()
        return self._when_exported

    def manifest(self):
        self._ensure_manifest()
        return self._manifest

    def _tail_position(self, name, spec):
        """Return the count, last step and hot column if it supplies the last row."""
        count, step = self._columnar_count_and_last_step(name, spec)
        hot = self._hot_columns.get(name)
        if hot is None:
            return count, step, None
        # Compaction may have committed a prefix of the sorted hot snapshot.
        steps = hot["indices"]
        if step is not None and steps[-1] <= step:
            return count, step, None
        overlap = bisect_right(steps, step) if step is not None else 0
        return count + len(steps) - overlap, steps[-1], hot

    @_retry_stale_manifest
    def rows(self, name):
        if name not in self._rows_cache:
            spec = self._metric_spec(name, allow_hot=True)
            self._rows_cache[name] = self._tail_position(name, spec)[0]
        return self._rows_cache[name]

    @_retry_stale_manifest
    def tail(self, name, *, dtype="standard"):
        """Read (last step, last value, observation count) for one metric.

        The sample and count share one read, including hot rows unless excluded.
        The value follows metric(name, idx=-1, dtype=dtype). Unknown names
        raise KeyError and empty metrics raise IndexError.
        """
        spec = self._metric_spec(name, allow_hot=True)
        count, step, hot = self._tail_position(name, spec)
        if not count:
            raise IndexError(f"index -1 out of range for metric {name} in run {self._run_name}")
        if hot is not None:
            storage = object if spec is None or spec["dtype"] == JSONL_DTYPE else _value_dtype(spec["dtype"])
            values = _values_array(hot["values"][-1:], storage)
        elif spec.get("values", {}).get("on") == "step":
            values = _sequence_array(spec, count - 1, 1, indices=[step])
        else:
            values = self._read_value_slice(name, spec, count - 1, 1)
            if self.kind == "dir" and not len(values):
                raise _ManifestStale(name)
        return np.uint32(step), self._convert_values(name, values, dtype)[0], count

    def _probe_metric_count(self, name, spec):
        if spec.get("indices") != "indices":
            return self._values_count(name, spec)
        if self.kind == "zip":
            return self._trim_size(self._zip_member_size(f"{name}.indices"), 4) // 4
        path = self.root / f"{name}.indices"
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            self._check_storage_metadata((name,))
            if self._missing_columnar_is_empty():
                return 0
            raise FileNotFoundError(f"missing indices file for {name} in run {self._run_name}")
        return self._trim_size(size, 4) // 4

    @_retry_stale_manifest
    def approx_max_rows(self, nprobes=12):
        """Estimate the largest metric row count with at most nprobes file probes.

        Closed index specs and finalized run_rows need no probes. Open numeric and
        explicit-index metrics share the budget across index-cadence groups. Hot rows
        and open JSONL metrics are excluded.
        """
        if not isinstance(nprobes, (int, np.integer)) or isinstance(nprobes, bool):
            raise TypeError("nprobes must be an integer")
        if nprobes < 0:
            raise ValueError("nprobes must be >= 0")
        nprobes = int(nprobes)
        self._ensure_manifest()
        if self._run_rows is not None:
            return self._run_rows

        max_rows = 0
        indices_candidates = []
        cadence_groups = {}
        for name, spec in self._manifest.items():
            indices_spec = spec.get("indices")
            if isinstance(indices_spec, (list, dict)):
                try:
                    segments = _segments_from_spec(indices_spec)
                    if not _segments_have_open_tail(segments):
                        count, _ = _segments_count_and_last(segments)
                        max_rows = max(max_rows, count)
                        continue
                    closed_rows, _ = _segments_count_and_last(segments[:-1])
                    _segments_count_and_last(segments, total_count=closed_rows)
                except (ValueError, RuntimeError) as exc:
                    raise type(exc)(f"{exc} (metric {name}, run {self._run_name})") from exc
                if spec.get("dtype") == JSONL_DTYPE:
                    continue
                if spec.get("dtype") not in DTYPE_TO_NUMPY:
                    raise ValueError(f"unsupported dtype for {name} in run {self._run_name}: {spec.get('dtype')}")
                cadence_groups.setdefault(int(segments[-1]["step"]), []).append((
                    (-closed_rows, int(segments[0]["start"])),
                    name,
                    spec,
                ))
            elif indices_spec in ("indices", "ranges"):
                if indices_spec == "ranges" and spec.get("dtype") == JSONL_DTYPE:
                    continue
                indices_candidates.append(((0, 0), name, spec))
            else:
                raise RuntimeError(f"invalid indices spec for {name} in run {self._run_name}: {indices_spec}")

        groups = []
        if indices_candidates:
            groups.append(indices_candidates)
        groups.extend(cadence_groups[cadence] for cadence in sorted(cadence_groups))
        for group in groups:
            group.sort(key=lambda candidate: candidate[0])

        if sum(len(group) for group in groups) <= nprobes:
            candidates = [candidate for group in groups for candidate in group]
        else:
            candidates = []
            positions = [0] * len(groups)
            while len(candidates) < nprobes:
                for idx, group in enumerate(groups):
                    if positions[idx] < len(group):
                        candidates.append(group[positions[idx]])
                        positions[idx] += 1
                        if len(candidates) == nprobes:
                            break

        for _, name, spec in candidates:
            max_rows = max(max_rows, self._probe_metric_count(name, spec))
        return max_rows

    @_retry_stale_manifest
    def metrics(self):
        self._ensure_manifest()
        self._ensure_hot()
        return sorted(set(self._manifest.keys()) | set(self._hot_columns.keys()))

    def _columnar_count_and_last_step(self, name, spec, values_count=None):
        if spec is None:
            return 0, None
        indices_spec = spec.get("indices")
        if indices_spec == "ranges":
            count, records = self._range_snapshot(name, spec)
            if values_count is not None:
                count = min(count, values_count)
            return count, self._range_step(records, count - 1) if count else None
        indices_count, indices_last = self._indices_count_and_last(name, indices_spec)
        if indices_count == 0:
            return 0, None
        if values_count is None:
            values_count = self._values_count(name, spec)
        count = min(indices_count, values_count)
        if count <= 0:
            return 0, None
        if count == indices_count:
            return count, indices_last
        idx = count - 1
        if isinstance(indices_spec, (list, dict)):
            try:
                segments = _segments_from_spec(indices_spec)
                total_count = count if _segments_have_open_tail(segments) else None
                for start, seg_count, step, _ in _segments_with_counts(segments, total_count=total_count):
                    if idx < seg_count:
                        return count, int(start + idx * step)
                    idx -= seg_count
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{exc} (metric {name}, run {self._run_name})") from exc
            raise RuntimeError(f"indices spec shorter than expected for {name} in run {self._run_name}")
        if indices_spec == "indices":
            if self.kind == "zip":
                valid = self._trim_size(self._zip_member_size(f"{name}.indices"), 4)
                offset = idx * 4
                if offset + 4 > valid:
                    return count, indices_last
                last_step = int(np.frombuffer(self._read_zip_slice(f"{name}.indices", offset, 4), dtype=np.uint32)[0])
                return count, last_step
            path = self.root / f"{name}.indices"
            try:
                with path.open("rb") as fh:
                    fh.seek(0, 2)
                    valid = self._trim_size(fh.tell(), 4)
                    offset = idx * 4
                    if offset + 4 > valid:
                        return count, indices_last
                    fh.seek(offset)
                    last_step = int(np.frombuffer(fh.read(4), dtype=np.uint32)[0])
            except FileNotFoundError:
                self._check_storage_metadata((name,))
                if self._missing_columnar_is_empty():
                    return 0, None
                raise FileNotFoundError(f"missing indices file for {name} in run {self._run_name}")
            return count, last_step
        raise RuntimeError(f"invalid indices spec for {name} in run {self._run_name}: {indices_spec}")

    def _columnar_indices(self, name, spec):
        if spec is None:
            return np.asarray([], dtype=np.uint32)
        indices_spec = spec.get("indices")
        if indices_spec == "ranges":
            count, records = self._range_snapshot(name, spec)
            return self._range_indices_chunks(records, [(0, count)] if count else [])
        indices_count, _ = self._indices_count_and_last(name, indices_spec)
        if indices_count == 0:
            return np.asarray([], dtype=np.uint32)
        values_count = self._values_count(name, spec)
        count = min(indices_count, values_count)
        if count <= 0:
            return np.asarray([], dtype=np.uint32)
        if isinstance(indices_spec, (list, dict)):
            try:
                segments = _segments_from_spec(indices_spec)
                total_count = count if _segments_have_open_tail(segments) else None
                indices = _segments_to_array(segments, total_count=total_count)
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{exc} (metric {name}, run {self._run_name})") from exc
            if count < indices.size:
                return indices[:count]
            return indices
        if indices_spec == "indices":
            if self.kind == "zip":
                valid = self._trim_size(self._zip_member_size(f"{name}.indices"), 4)
                count = min(count, valid // 4)
                if count <= 0:
                    return np.asarray([], dtype=np.uint32)
                return np.frombuffer(self._read_zip_slice(f"{name}.indices", 0, count * 4), dtype=np.uint32)
            path = self.root / f"{name}.indices"
            try:
                with path.open("rb") as fh:
                    fh.seek(0, 2)
                    valid = self._trim_size(fh.tell(), 4)
                    count = min(count, valid // 4)
                    if count <= 0:
                        return np.asarray([], dtype=np.uint32)
                    fh.seek(0)
                    data = fh.read(count * 4)
            except FileNotFoundError:
                self._check_storage_metadata((name,))
                if self._missing_columnar_is_empty():
                    return np.asarray([], dtype=np.uint32)
                raise FileNotFoundError(f"missing indices file for {name} in run {self._run_name}")
            data = data[:self._trim_size(len(data), 4)]
            if not data:
                return np.asarray([], dtype=np.uint32)
            return np.frombuffer(data, dtype=np.uint32)
        raise RuntimeError(f"invalid indices spec for {name} in run {self._run_name}: {indices_spec}")

    def _columnar_values(self, name, spec):
        if spec is None:
            return np.asarray([], dtype=object)
        if "values" in spec:
            return self._read_value_slice(name, spec, 0, self._metric_count(name, spec))
        if spec.get("indices") == "ranges":
            return self._read_value_slice(name, spec, 0, self._range_snapshot(name, spec)[0])
        dtype = spec.get("dtype")
        if dtype == JSONL_DTYPE:
            indices_count, _ = self._indices_count_and_last(name, spec.get("indices"))
            if indices_count == 0:
                return np.asarray([], dtype=object)
            values = self._read_jsonl_values(name)
            if not values:
                return np.asarray([], dtype=object)
            count = min(indices_count, len(values))
            if count <= 0:
                return np.asarray([], dtype=object)
            if len(values) > count:
                values = values[:count]
            return _values_array(values, object)
        if dtype not in DTYPE_TO_NUMPY:
            raise ValueError(f"unsupported dtype for {name} in run {self._run_name}: {dtype}")
        indices_count, _ = self._indices_count_and_last(name, spec.get("indices"))
        if indices_count == 0:
            return np.asarray([], dtype=_value_dtype(dtype))
        values_count = self._values_count(name, spec)
        count = min(indices_count, values_count)
        if count <= 0:
            return np.asarray([], dtype=_value_dtype(dtype))
        return _decode_numeric(self._read_numeric_bytes(name, dtype, 0, count), dtype)

    def _hot_tail(self, name, spec, columnar_count):
        """Hot rows beyond the captured columnar prefix, as (steps, values list)."""
        if not self._ensure_hot():
            return np.asarray([], dtype=np.uint32), []
        last_step = None
        if spec is not None:
            # Resolve the captured count, not a larger prefix added by compaction.
            # Cheap: stat + tail peek, not a full indices read.
            _, last_step = self._columnar_count_and_last_step(name, spec, columnar_count)
        return self._hot_for_metric(name, last_step)

    def _hot_for_metric(self, name, last_step):
        self._ensure_hot()
        col = self._hot_columns.get(name)
        if not col:
            return np.asarray([], dtype=np.uint32), []
        indices = []
        values = []
        for step, value in zip(col["indices"], col["values"]):
            if last_step is None or step > last_step:
                indices.append(step)
                values.append(value)
        return np.asarray(indices, dtype=np.uint32), values

    def _metric_indices_full(self, name):
        spec = self._metric_spec(name, allow_hot=True)
        columnar = self._columnar_indices(name, spec)
        last_step = int(columnar[-1]) if columnar.size else None
        hot_idx, _ = self._hot_for_metric(name, last_step)
        if hot_idx.size == 0:
            return columnar
        if columnar.size == 0:
            return hot_idx
        return np.concatenate([columnar, hot_idx])

    def _metric_values_full(self, name):
        spec = self._metric_spec(name, allow_hot=True)
        columnar = self._columnar_values(name, spec)
        _, hot_values = self._hot_tail(name, spec, len(columnar))
        if not hot_values:
            return columnar
        dtype = object if spec is None or spec.get("dtype") == JSONL_DTYPE else _value_dtype(spec["dtype"])
        hot_arr = _values_array(hot_values, dtype)
        if columnar.size == 0:
            return hot_arr
        return np.concatenate([columnar, hot_arr])

    def _metric_full(self, name):
        spec = self._metric_spec(name, allow_hot=True)
        indices = self._columnar_indices(name, spec)
        values = self._columnar_values(name, spec)
        # A compaction can land between these reads. Keep their common durable prefix,
        # then merge the hot tail against that same prefix boundary.
        count = min(len(indices), len(values))
        indices = indices[:count]
        values = values[:count]
        last_step = int(indices[-1]) if count else None
        hot_indices, hot_values = self._hot_for_metric(name, last_step)
        count = min(len(hot_indices), len(hot_values))
        hot_indices = hot_indices[:count]
        hot_values = hot_values[:count]
        dtype = (
            object if spec is None or spec.get("dtype") == JSONL_DTYPE else _value_dtype(spec["dtype"])
        )
        return (
            self._concat([indices, hot_indices], np.uint32),
            self._concat([values, _values_array(hot_values, dtype)], dtype),
        )

    @_retry_stale_manifest
    def metric_indices(self, name, start=None, stop=None, istart=None, istop=None, vstart=None, vstop=None):
        if self._selector_kind(start, stop, istart, istop, vstart, vstop) is None:
            return self._metric_indices_full(name)
        selected = self._metric_select(name, start, stop, istart, istop, vstart, vstop, want_values=False)
        if selected is None:
            indices, values = self._metric_full(name)
            return self._apply_selector(indices, values, start, stop, istart, istop, vstart, vstop)[0]
        return selected[0]

    def _convert_values(self, name, values, dtype):
        return _convert_values(name, values, dtype, getattr(self, "_manifest", {}).get(name))

    @_retry_stale_manifest
    def metric_value_bytes(self, name):
        """Read a numeric metric as (storage dtype name, encoded bytes).

        Raw columns pass through without decoding. Sequences and any hot tail
        are encoded in the same dtype. Only complete, indexed rows are returned.
        """
        spec = self._metric_spec(name, allow_hot=True)
        dtype = spec.get("dtype") if spec is not None else None
        if dtype not in DTYPE_TO_NUMPY:
            raise ValueError(f"numeric storage dtype required for {name} in run {self._run_name}")
        count = self._metric_count(name, spec)
        if "values" in spec:
            data = _encode_numeric(self._read_value_slice(name, spec, 0, count), dtype)
        else:
            data = self._read_numeric_bytes(name, dtype, 0, count)
        _, hot_values = self._hot_tail(name, spec, len(data) // DTYPE_ITEMSIZE[dtype])
        return dtype, data + (_encode_numeric(hot_values, dtype) if hot_values else b"")

    @_retry_stale_manifest
    def metric_values(self, name, start=None, stop=None, istart=None, istop=None, vstart=None, vstop=None, *, dtype="standard"):
        """Read metric values, converting only the selected rows.

        Standard reads return int64 when integers fit, object arrays of Python
        integers for i128 and larger u64 values, and retain float32/float64 precision.
        Use dtype="storage" for the stored type, or a NumPy dtype for an explicit
        conversion. Integer conversions reject overflow and fractional truncation.
        """
        if self._selector_kind(start, stop, istart, istop, vstart, vstop) is None:
            values = self._metric_values_full(name)
        else:
            selected = self._metric_select(name, start, stop, istart, istop, vstart, vstop, want_indices=False)
            if selected is None:
                indices, values = self._metric_full(name)
                values = self._apply_selector(indices, values, start, stop, istart, istop, vstart, vstop)[1]
            else:
                values = selected[1]
        return self._convert_values(name, values, dtype)

    def table(self, names, on="step", start=None, stop=None, istart=None, istop=None, vstart=None, vstop=None, *, dtype="standard"):
        """Read several metrics step-aligned: (steps, {name: values}), all equal length,
        keeping only steps present in every requested metric.

        Selectors select rows of the `on` column. With the default on="step" that is the
        aligned table itself (vstart/vstop are not meaningful there); with a metric name,
        vstart/vstop select by that metric's values and the other columns follow.

        dtype applies to all value columns, or can map names to individual dtypes;
        omitted names use "standard". Conversion follows alignment and selection.
        Steps always remain uint32.
        """
        names = (names,) if isinstance(names, str) else tuple(names)
        if not names:
            raise ValueError(f"table() needs at least one metric name in run {self._run_name}")
        if isinstance(dtype, Mapping):
            unknown = dtype.keys() - set(names)
            if unknown:
                raise ValueError(f"dtype specified for unrequested table metrics: {sorted(unknown)}")
        steps, columns = self._table_storage(names, on, start, stop, istart, istop, vstart, vstop)
        return steps, {
            name: self._convert_values(name, values, dtype.get(name, "standard") if isinstance(dtype, Mapping) else dtype)
            for name, values in columns.items()
        }

    @_retry_stale_manifest
    def _table_storage(self, names, on, start, stop, istart, istop, vstart, vstop):
        kind = self._selector_kind(start, stop, istart, istop, vstart, vstop)
        if on == "step" and kind == "position" and len(names) == 1:
            # No intersection can change the row positions. Seek directly.
            on = names[0]
        if on == "step":
            if kind == "value":
                raise ValueError("vstart/vstop need a metric as the `on` column")
            # Step ranges push down to every column; positions apply to the joined table.
            sel = {"start": start, "stop": stop} if kind == "step" else {}
            columns = {name: self.metric(name, dtype="storage", **sel) for name in names}
            column_values = iter(columns.values())
            steps = next(column_values)[0]
            # Equal-cadence columns need neither an intersection nor remapping.
            same_indices = True
            for idx, _ in column_values:
                if idx is steps or (len(idx) == len(steps) and np.array_equal(idx, steps)):
                    continue
                same_indices = False
                steps = np.intersect1d(steps, idx, assume_unique=True)
            if kind == "position":
                chunks = self._position_slice(len(steps), istart, istop)
                lo, hi = chunks[0] if chunks else (0, 0)
                if same_indices:
                    return steps[lo:hi], {name: vals[lo:hi] for name, (_, vals) in columns.items()}
                steps = steps[lo:hi]
            elif same_indices:
                return steps, {name: vals[:len(steps)] for name, (_, vals) in columns.items()}
        else:
            steps, on_values = self.metric(on, start=start, stop=stop, istart=istart, istop=istop, vstart=vstart, vstop=vstop, dtype="storage")
            columns = {}
            for name in names:
                if name == on:
                    columns[name] = (steps, on_values)
                elif len(steps):  # Other columns only need the selected step window.
                    columns[name] = self.metric(name, start=int(steps[0]), stop=int(steps[-1]), dtype="storage")
                else:
                    columns[name] = self.metric(name, istart=0, istop=0, dtype="storage")
            same_indices = True
            for idx, _ in columns.values():
                if idx is steps or (len(idx) == len(steps) and np.array_equal(idx, steps)):
                    continue
                same_indices = False
                steps = np.intersect1d(steps, idx, assume_unique=True)
            if same_indices:
                return steps, {name: vals[:len(steps)] for name, (_, vals) in columns.items()}
        # A live write can extend vals after idx was read, so direct reuse still trims
        # the not-yet-indexed tail.
        return steps, {
            name: vals[:len(steps)] if idx is steps or (len(idx) == len(steps) and np.array_equal(idx, steps))
            else vals[np.searchsorted(idx, steps)]
            for name, (idx, vals) in columns.items()
        }

    @_retry_stale_manifest
    def metric(self, name, idx=None, start=None, stop=None, istart=None, istop=None, vstart=None, vstop=None, *, dtype="standard"):
        """Read (uint32 steps, values), with the same dtype policy as metric_values.

        idx selects from the filtered rows; scalar reads return numeric scalars
        of the requested dtype. Conversion happens after all selection.
        """
        if self._selector_kind(start, stop, istart, istop, vstart, vstop) is None:
            if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
                if idx == -1:
                    return self.tail(name, dtype=dtype)[:2]
                # Fast path: seek-read just the one requested row instead of the whole column.
                indices, values = self._metric_select(name, None, None, int(idx), int(idx) + 1, None, None)
                if len(indices) != 1:
                    raise IndexError(f"index {idx} out of range for metric {name} in run {self._run_name}")
                return indices[0], self._convert_values(name, values, dtype)[0]
            indices, values = self._metric_full(name)
        else:
            selected = self._metric_select(name, start, stop, istart, istop, vstart, vstop)
            if selected is None:
                indices, values = self._apply_selector(
                    *self._metric_full(name),
                    start, stop, istart, istop, vstart, vstop,
                )
            else:
                indices, values = selected
        if idx is None:
            return indices, self._convert_values(name, values, dtype)
        return indices[idx], self._convert_values(name, values[idx], dtype)
