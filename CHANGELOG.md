# Changelog

All notable changes to this project are documented in this file.

## 0.28.0

- `Metrics` can query several local directories and HTTP servers in parallel.
  Reads preserve run order and report duplicate owners and unavailable sources.
- Added `db.resolve(runs)` to reuse source assignments for repeated reads
  while keeping the data fresh.

## 0.27.0

- Added `Metrics.table()` and `POST /runs/table` to align metrics by step
  within each run. Select by step, row position or metric value. Remote
  queries align on the server and transfer only the selected rows.
- `Reader.table()` accepts a single metric name and reads position slices
  of one column directly.

## 0.26.1

- Fixed step ranges that could wrap around with unsigned NumPy bounds
  or overflow with very large integers.
- Value ranges now select the same rows in full scans, binary searches
  and live data, even near float32 boundaries or above `2**53`.
- Filtering an empty JSON column by value now returns an empty result.

## 0.26.0

- Added `plattli-serve --dataset /experiments` to serve runs over HTTP.
  It listens on loopback by default. Open `/api/doc` for the endpoint reference.
- Use `Metrics("http://127.0.0.1:8080/api")` with the same queries as a local
  dataset. Remote reads preserve exact integers, JSON samples, live steps,
  counts and partial results. Config comparisons and `hot_tail="auto"` apply
  across the whole selection, even when split into several requests.
- Embed `plattli.server.MetricsAPI` in another server with a custom URL prefix
  and a choice of operations.

## 0.25.0

- Added `plattli.metrics.Metrics` for querying runs across local or mounted
  directories. Read known IDs directly, discover runs lazily, compare
  configs and fetch samples, counts or independent NumPy columns.
- Batches share a bounded worker pool and include live rows by default.
  `BatchError` preserves partial results. Pass `errors="collect"` to receive
  successes and errors together.
- Fixed a failed hot log read leaving a partial snapshot in `Reader` that
  could silently hide recent samples on subsequent reads.

## 0.24.0

- Added `Reader.tail(name, *, dtype="standard")` for monitoring training
  progress. It returns `(step, value, count)` with the latest sample and
  the metric's exact observation count from the same read. With
  `exclude_hot=True`, both cover only compacted rows.
- Unfiltered `Reader.metric(name, idx=-1)` now uses the same fast path as
  `tail()`, avoiding a second read of the last explicit index. It still
  returns `(step, value)`.
- On Python 3.11, reading a slice of an uncompressed ZIP member now skips
  directly to the requested bytes. Short reads of archived values or indices
  raise `zipfile.BadZipFile` without retrying.

## 0.23.1

- Fixed `Reader(exclude_hot=True)` silently returning empty data when a required
  value or index file was missing from a finalized run. A live metric awaiting
  its first compaction can still have zero compacted observations.
- JSON list measurements now occupy one element each in a one-dimensional
  object array. Equal-length lists no longer add an extra dimension, and
  lists of different lengths work across compaction, slices and tables.
- Fixed value range queries on monotonic `u64` columns with NumPy 1.x.
  For example, `vstop=2**63 - 1` could include `2**63`.
- Sped up reads of wide live runs by validating each distinct metric name
  once per hot snapshot.
- Reduced file checks and manifest reads for metrics with open-ended inline
  indices, especially on network filesystems.
- Raised the declared NumPy minimum to 1.23 for object arrays created with
  `np.fromiter`.

## 0.23.0

- Config links within a run now use relative paths so they survive moves.
  If an older `plattli/config.json` link breaks, `Reader.config()` falls back
  to the run's top-level `config.json`.

## 0.22.0

- Added signed `i128` for Python integers beyond 64 bits, returned as object arrays
  of Python integers. Regular values use inline sequences; irregular values use
  16-byte little-endian signed integers. Promotion, resume, and range reads preserve
  exact values. Integer storage rejects values outside `[-2**127, 2**127 - 1]`
  before applying a write.
- Standard reads now return Python integers for `u64` values above signed int64,
  matching `i128` reads instead of raising. Explicit int64 casts still check bounds.
- Added `Reader.metric_value_bytes()` for numeric byte transport without decoding
  raw columns, plus public `encode_numeric`, `DTYPE_TO_NUMPY`, and `DTYPE_ITEMSIZE`.

## 0.21.1

- Added inline value sequences: numeric constants and integer arithmetic sequences
  are stored in the manifest (`values`) instead of a value file, including during
  live logging. Integer sequences can follow sample positions or logging steps, so
  logging every N steps and once at the final step still compresses. Fixed-width
  metrics fall back to raw arrays when the pattern breaks. Older readers cannot
  read this encoding.
- Floating values compress only as constants; changing and nonfinite floats use
  raw arrays. Constant compression preserves the sign of zero.
- Live `DirectWriter` sequences use a small `<metric>.values` head whose length
  comes from the indices file. Closed inline values stay cached in a `Reader`
  until `refresh()`.
- Added binary `.ranges` index files for metrics with many regular segments.
  `finish(optimize=True)` may now write `"indices": "ranges"`; older readers
  cannot read that representation. Upgrade readers before producing these runs.
- Added `python -m plattli.optimize_indices PATH` to optimize an offline run
  directory or archive without changing values, config, or run metadata.
- Added `CompactingWriter(..., live_indices="auto" | "explicit")`. Automatic live
  range storage requires at least 32 samples per range and falls back to explicit
  indices when recent batches add ranges too frequently. Explicit mode avoids
  range-file publication syncs during live compaction. Finish-time optimization
  remains size-based, independently of the live setting.
- Fixed resume dropping later segments when a preceding segment's canonical stop
  extends past the next segment's start.
- Fixed reader gaps during hot-log rotation while preserving active-row precedence.
- Resume preserves already open range tails when it discards no rows, allowing short
  cadence continuations without index rewrites or an unnecessary switch to explicit
  indices. Rewinds close the tail, and later hot-log recovery passes leave it closed
  so readers with an older value count cannot extrapolate over replacement rows.
- Resume skips unchanged range and value writes. Finish-time index optimization
  shares the offline planner, skips unchanged encodings, and batches manifest
  publication across metrics.

## 0.19.0 - 2026-09-22
- Breaking API change: metric reads now default to signed `int64` for integers,
  independently of compact storage. Float widths and `uint32` steps are unchanged.
  Per-read `dtype` overrides select storage types or explicit NumPy types;
  `table` also accepts per-column overrides.
- Writers lazily widen storage when new measurements request wider types, including
  after resume. Matching explicit narrow types stay narrow across preemption.
  Integer conversions reject overflow, and signed/unsigned promotion stays exact.
- BulkWriter now follows the streaming writers' dtype rules, preserves explicit
  `float64`, and rejects float inputs into integer metrics instead of silently casting.
- Integer inputs into float metrics must be exactly representable at the current
  width or after promotion to `float64`. Finite float overflow raises; explicit NaN
  and infinity remain supported.
- All writers validate complete input batches before changing metric data or dtypes.
  Step-range validation remains active under `python -O` and precedes resume or
  overwrite operations.
- Aligned table reads retry the entire table on observed storage dtype changes and
  preserve generator inputs across validation and retries.
- Constructor option and configuration validation precedes resume side effects;
  compacting writers validate pending steps on every publication path.
- Steps reject non-integers and booleans; NumPy integer steps cannot wrap on increment.
- Bulk overwrites stage replacement output, retire the previous representation, and
  preserve unrelated files and configs sourced from the previous output.
- Finalized resume validates config paths against archive directories before extraction.
  Config replacement is atomic and leaves external config targets unchanged.
- JSON measurements are snapshotted during `write()`, so caller mutations cannot
  change buffered or background writes.
- Recovery and finalization clean obsolete metric representations left by interrupted
  publication, preventing discarded rows from leaking into finalized archives.
- Readers detect hot-only metrics moving into columnar storage instead of returning
  stale empty results. JSONL conversion drops emptied columns on rewind so discarded
  rows no longer determine their dtype.

## 0.11.0 - 2026-07-11
- Breaking API change: `PlattliBulkWriter` is now `BulkWriter`. Update imports and
  constructor calls; no compatibility alias is provided.
- `CompactingWriter` now requires `hotsize` as a keyword argument.
- Unified `write()` support across writers: pass one metrics dict, keyword metrics,
  or both (without duplicate names).
- Added aligned multi-column reads with `Reader.table()` and live-run cache reset
  with `Reader.refresh()`.
- Improved crash-safe resume and background compaction, including finalized-archive
  path validation and protection against accidental `BulkWriter` overwrites.
- Metric names must be safe relative paths and may not use reserved metadata or hot-log
  names (`step`, `run_rows`, `when_exported`, `hot`, or `hot.compacting`).

## 0.1.0 - 2026-01-03
- Initial release extracted from flattlibrettli.
- PlattliWriter API and jsonl2plattli CLI.
