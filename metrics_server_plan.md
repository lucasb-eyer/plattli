# Plättli metrics server and Python client

Revised 2026-12-16 against Plättli `248df0d` and Flättlibrettli `d2d8e1b`. The APIs below are proposals. The regression table records the six existing FBI fixes.

**The first release should let a dashboard poll known runs without scanning the experiment repository.** A notebook gets the latest measurements and exact per-metric counts locally or over HTTP. Switching between `plattli-serve` and `fbi-serve` requires changing only the API URL.

Keep `Reader` for a single run. Build `Metrics` for one dataset, which can contain several filesystem roots. Both servers embed the same Plättli routes in process. FBI owns plotting, shares, preferences, browser transport and the UI.

Start with two independent Reader fixes and the tail operation. They benefit existing callers before either server changes. Reuse the values endpoint for polling. Defer new storage formats, framework integrations and persistent result caches until measurements or a concrete consumer justify them.

## Delivery order

| Step | Deliverable | Exit check |
| --- | --- | --- |
| 1 | Fix compacted reads and JSON columns in `Reader`, then add `Reader.tail()`. | Ship independently. Verify counts, exact values and numeric read sizes across compaction. |
| 2 | Build local `Metrics` with direct lookup, lazy listing and bounded workers. | A caller with known IDs performs no recursive scan. Compare with fresh readers. |
| 3 | Build `plattli-serve` and the remote client together. | Run the local contract tests over HTTP, including freshness, errors and resource limits. Smoke-test an installed wheel without FBI. |
| 4 | Switch FBI to delegation. | Run the same client suite against both servers in CI. Verify browser refresh and the plotting fast path. This completes v1. |
| 5 | Add exact ranged `table()` locally and over HTTP. | Match `Reader.table` and measure bytes for narrow windows. |
| 6 | Add multi-source routing. | Test duplicate owners, outages and cross-source comparison. |
| 7 | Optionally connect FBI's browser directly to standalone hosts. | Test a mixed session without requiring an iframe on Plättli hosts. |

## Python API

```python
from plattli import Reader
from plattli.metrics import Metrics

with Reader("/experiments/sweep/42") as r:
    step, value, count = r.tail("train/loss")

db = Metrics("/experiments")  # or Metrics("https://host/team/api")
runs = ["sweep/42", "sweep/43"]  # supplied by a scheduler
latest = db.tail(runs, ["train/loss", "eval/accuracy"])
for run in runs:
    step, loss, observations = latest[run]["train/loss"]
    print(run, step, loss, observations)

info = db.info(runs)
varying = db.what_varies(runs)
samples = db.values(runs, ["train/loss"], index=0)
curves = db.columns(runs, ["train/loss", "eval/accuracy"])
steps, loss = curves["sweep/42"]["train/loss"]
```

- Keep the run dimension and input order even for one run. Empty selections never expand to all runs. Each metric keeps its own logging cadence. `values` returns (step, value) pairs, defaulting to `index=-1`. `columns` returns (uint32 steps, NumPy values) pairs using `Reader`'s standard and storage dtype rules.
- `info` returns config, metric names, approximate maximum rows, export time and manifest hash. `what_varies` compares saved top-level config fields across the entire selection, distinguishing absent keys from explicit nulls.
- Raise a batch exception by default with partial results and errors attached. With `errors="collect"`, return `(results, errors)`. Identify the source, run, metric when applicable, and error code. A logged null is a successful sample.

### Latest step, value and count from one read

For logging steps `[2, 4, 9]` and values `[1.0, 0.5, 0.25]`, `tail` returns `(9, 0.25, 3)` regardless of the lengths of other columns. Return the same exact scalar as `metric(name, idx=-1)`, including large integers and JSON. Match its `KeyError` for unknown names and `IndexError` for empty metrics. Map these to `column_not_found` and `index_out_of_range` in batches.

In `plattli/reader.py`, reuse the read and retry logic behind `rows` and `_metric_select`. Capture hot rows first. Use `_columnar_count_and_last_step` once for the committed prefix, then count only hot samples newer than that boundary. Take the last such sample or read the final committed value with `_read_value_slice`. Retry the whole operation on a storage transition. Calling `rows()` and `metric()` separately can combine different observations.

Test overlap during log rotation, hot-only metrics, unequal cadences, partial trailing rows, raw and inline i128, step-based sequences, explicit indices, ranges and archives. Instrument a long fixed-width column to reject full reads and verify at most one stored value is fetched on a stable read. Range metadata, wide hot logs and JSONL can still require scanning. Existing long-lived reader rules apply. Refresh a live reader for new writes and reopen a replaced archive.

### Two Reader fixes before extraction

1. **Missing files under `exclude_hot`.** Tighten `_missing_columnar_is_empty`. A live metric awaiting first compaction can legitimately have zero committed rows. A finalized directory missing a required file must fail in both modes. Delete a three-row raw value file and require `column_read_failed` for include, exclude and over-budget auto. Never return success with three steps and zero values. Preserve the existing test that excluded reads never open the hot logs.
2. **JSON lists across compaction.** Build one-dimensional object arrays with one object per observation on every hot, compacted and sliced path. NumPy can turn equal-length lists into an extra dimension. Log `[0]`, `[1]`, then `[2, 3]` across a compaction boundary. Check shape `(3,)` for the full column and one object per selected row in slices, tables and bundles. The last sample must remain `[2, 3]` before and after finalization.

## Known IDs and discovery

```sh
plattli-serve --dataset /experiments --dataset /scratch --hidden-dataset /archive --maxdepth 3
```

```python
db = Metrics(roots=["/experiments", "/scratch"], hidden_roots=["/archive"], max_depth=3)
runs = db.runs(prefix="sweep/42", include_hidden=True)
```

**Explicit reads.** Resolve each exact ID across all configured roots, even with a warm index. Probe only its candidate paths. This deliberately changes FBI's shortcut for visible hits. Test construction and direct reads with recursive scans forbidden, then repeat with a warm index.

- Apply the same named-archive and directory rules every time. An archive wins over its old live directory. Preserve one retry across finalization.
- Multiple owners are ambiguous. Report `run_read_failed` for an unreadable candidate even alongside a valid copy. Only confirmed absence everywhere means `run_not_found`. Keep permissive format probes such as `is_run` separate.
- When a move is detected, remove the obsolete visible entry. Never insert a hidden path into the visible map. Recheck a suspected duplicate against current locations before reporting it.

**Discovery.** Separate `PlattliIndex` from FBI preferences. Build the visible index on the first listing or explicit refresh. Scan hidden roots only for hidden-inclusive listings. Match the CLI's roots, depth default (2) and exclusions locally. The remote server owns its root configuration. Depth, exclusions and hides govern discovery. Explicit IDs remain readable. FBI supplies hidden prefixes before the first scan and on preference changes. Preserve nested rules, pruning and targeted rescans on unhide.

`runs()` returns sorted IDs. Filter both visible and hidden results on path segment boundaries. FBI's current HTTP `prefix` only restricts hidden discovery. `db.refresh(prefixes=...)` rescans selected subtrees. Report incomplete scans and never present a partial index as a complete listing.

## Hot rows and freshness

- Python sample, tail, column and future table reads default to `hot_tail="include"`. Send it explicitly over HTTP. `Reader.tail` respects the reader's `exclude_hot` setting. Counts always describe the returned view. FBI can keep its viewer default of `auto`. An excluded hot-only metric has an empty column and no latest sample.
- For explicit `auto`, sum the available metric counts once across distinct selected runs on each source **before chunking**. Pass the same `hot_metric_count` on every chunk to the existing budget policy. Skip that planning work for explicit include or exclude. Test one large request and multiple small chunks on both sides of the budget.
- Use `X-Plattli-Hot-Tail` for the resolved policy on sample and bundle responses. Expose it as `results.hot_tail[run]` on the Python result mapping. `exclude` means recent rows may be missing. Determining whether any were actually omitted would require reading the skipped logs.

**Freshness guarantee.** Once a completed write is visible to a newly opened reader, the next Python call with the same tail policy should see it. This covers `info`, `what_varies`, `values`, `tail` and `columns` through every backend. Each run is read independently. No atomic snapshot across writers is promised.

Open one reader per run task and share it across that run's metrics. Keep the listing index. Start fresh reads without persistent metadata caches, completed-response reuse or joining requests that began before the write. A manifest hash cannot establish freshness. Reopening a replaced archive is required even when the path and hash are unchanged. Retain `refresh` for discovery and `drop-runs` for targeted invalidation. For retained caches such as FBI series, advance a generation on invalidation so earlier work cannot be joined or republished after the reset.

### Required lifecycle tests

Prime the relevant operations, change the data, then repeat identical calls immediately. On FBI `d2d8e1b`, resuming at step 4 reproduced the failure. The sample returned step 4 while the bundle still ended at 9 and `info` returned the old config. Use barriers for overlapping requests and avoid sleeps or manual cache drops to make fresh reads pass.

| Change | Required observation |
| --- | --- |
| Append step 9 after step 2 | `values`, `tail` and `columns` agree on step 9 and the new value. |
| Add a metric and finish with config overrides | `info` and `what_varies` reflect the new names and config, with and without ZIP. Repeat with a different batch. |
| Finish at 9 with `zip=False`, resume at 4 and replace the sample | History after 4 disappears. Latest value, count and config match a new reader. |
| Atomically replace an archive with identical metrics and a changed config | The new config appears even with the same path and manifest hash. |
| Move a run from visible to hidden storage | Explicit reads continue. Once recognized, visible listing omits it and hidden-inclusive listing contains it once. |
| Put the same ID in both roots | Explicit lookup reports ambiguity before and after discovery, regardless of root order. |
| Pause an old request, refresh or drop, then release it | A subsequent call sees new data. Late work cannot repopulate the index or response caches. |

**Browser freshness is separate.** On explicit data refresh, test FBI's server invalidation, run/config and series caches, RAM, disk bundles and Pyodide state together. Repeat the append and rewind cases with the disk cache enabled. Scope disk keys to the source or invalidate on source changes. Prevent late responses from restoring stale entries. Automatic live updates on every plot are outside v1.

## Serving and embedding

Put the dataset and client in `plattli.metrics` and the HTTP code in `plattli.server`. Construct one dataset and one route handler per server. Keep local calls free of HTTP and ZIP serialization. Share request validation, error translation and JSON/ZIP encoding in plain functions. A small dispatcher takes method, path, query and body and returns status, headers and bytes or a stream. The HTTP adapter owns sockets, compression and disconnects.

A host can mount a prefix and select operations. Generate links, capabilities and docs from the enabled routes. Test a subset under `/team/api` with refresh and cache operations disabled. Verify that disabled routes are unreachable and absent from discovery. Leave framework-specific adapters such as FastAPI to their consumers.

Both servers expose the full metrics API at `/api` by default. Preserve these paths relative to the API root.

| Routes | Responsibility |
| --- | --- |
| `GET /runs`, `POST /runs/info`, `POST /runs/what_varies` | Listing, metadata and stored config comparisons. |
| `POST /runs/values` | Independent samples. Implement `Metrics.tail` with `include_count=true` at `index=-1`, using `Reader.tail`. Advertise the capability. Add `count` to each successful sample only on request. Reject count requests at other indices. |
| `POST /plattli/columns/bundle` | Ordered ZIP metadata, independent columns and per-item errors. |
| `GET /plattli/columns/{values,indices}`, `GET /plattli/files/{run}` | Individual payloads and streaming existing archives. |
| `POST /refresh`, `POST /cache/drop-runs`, `GET/HEAD /health` | Discovery maintenance, invalidation and liveness. |

`plattli-serve` uses the standard threaded HTTP server with a `BaseHTTPRequestHandler` adapter and has no UI files. Keep loopback as default, optional TLS, opt-in browser origins, gzip and optional zstd. The API exposes configs and entire archives. The TLS flags provide no user login. Use SSH forwarding for remote notebooks by default.

FBI delegates in process, rejects unknown API paths before static fallback and composes discovery, API catalog, endpoint docs and `/llms.txt`. Load the metrics docs from the installed Plättli package. Keep `/runs/series`, expression evaluation, smoothing, shares, previews, preferences, iframe transport and static fallback in FBI. Share the run-batch helper with the series handler. Exact Python reads must never pass through plotting's float conversion.

**CI contract.** Maintain one parameterized client suite in Plättli. Run it locally and over loopback against `plattli-serve`. In FBI CI, use the same suite from the matching Plättli revision against `fbi-serve` on identical fixtures. Change only the URL for remote cases. Compare every public operation, defaults, ordering, dtypes, values, counts, policy and errors. Add future methods to the suite as they ship. Keep FBI out of Plättli's runtime dependencies.

## Resource limits and measurement

Start with one shared pool of `W` workers and **one ZIP response at a time per server** for column bundles and FBI series. This is a conservative starting limit to benchmark. Acquire the slot before submitting bulk work and release after delivery or disconnect. Bound outstanding bulk tasks to `max(1, W - 1)` and consume results incrementally in request order. With at least two workers, leave one available for short reads. Avoid retaining completed arrays in a list of futures. Close the pool on shutdown.

Test with a blocked large download and a second queued bundle. A small tail query must finish before the first download is released. Also block bulk computation and check that the tail can run. Verify cleanup on cancellation. One response can still be large. Measure peak resident memory through assembly, compression and slow delivery before deciding whether to spool ZIPs to disk.

### Baseline and benchmarks

Local synthetic baseline from 2026-12-16 on tmpfs, Python 3.14.10. Medians of seven sequential trials after warmup, opening a fresh reader per run. Each run had 25 dense hot rows and three compacted float32 values for the requested metric. Times cover all runs in the row.

| Current Reader workload | Latest sample | Latest sample plus `rows` | Latest compacted sample only |
| --- | ---: | ---: | ---: |
| One of 12,000 metrics in one run | 845 ms | 873 ms | 33 ms |
| One metric in each of 200 single-metric runs | 38 ms | 40 ms | 13 ms |

Processing the hot log dominates the wide case. A temporary experiment validating each distinct metric name once per hot snapshot reduced the latest-sample median to 160 ms. Benchmark that small change in `_ensure_hot` first. The measurements exclude HTTP and network storage. The proposed `tail` has yet to be implemented.

Benchmark `tail` against `metric(idx=-1)` plus `rows` on the same reader. Repeat the wide case and a dashboard sweep of hundreds of runs locally and on a network filesystem when available. Record opens, stats, bytes read, latency, throughput and peak memory at fixed concurrency. Measure Python and HTTP separately. A consistent count is valuable even where parsing the shared hot log dominates.

## Existing FBI regression coverage to carry over

| FBI commit | Behavior to preserve | Main regression tests |
| --- | --- | --- |
| `73f3020` | Live bundles carry actual logging steps, including irregular tails and hot-only columns. | `test_column_bundle_uses_actual_steps_for_irregular_and_hot_only_columns` |
| `04d10fb` | Structured samples round-trip. Stringified numbers are tagged and failures stay local to each metric. | `test_run_values_preserves_structured_samples_and_isolates_failures` |
| `fdb3323` | Explicit lookups and retries distinguish unreadable runs from missing IDs. | `test_unreadable_archives_are_not_missing_or_batch_fatal`, `test_direct_resolution_surfaces_unreadable_root` |
| `528a4ea` | Numbered ZIP members keep run and metric paths distinct. Disk cache reads follow the bundle metadata. | `test_column_bundle_separates_slashes_in_run_and_metric_names`, `test_metric_disk_cache.js` |
| `a127dba` | Only HTTP URLs decode percent escapes. JSON and dataset calls preserve literal IDs. | `test_run_ids_are_url_decoded_only_at_the_http_boundary`, `test_run_id_segments_are_never_silently_removed` |
| `d2d8e1b` | A new archive takes precedence over a readable indexed directory even when directory metadata was cached. | `test_new_archive_takes_precedence_over_readable_indexed_directory`, `test_new_corrupt_archive_cannot_be_masked_by_indexed_directory` |

Keep explicit steps for live bundles, compact archive sequences and raw i128 transport. Verify values and indices by decoding actual ZIP members. Keep sample tags `decimal_int` and `nonfinite_float` distinct from ordinary text. Preserve JSON objects and nulls. Isolate metric failures and test healthy siblings. Cover directory-to-archive retries and dtype changes.

## After v1

### Exact tables

Add `db.table(runs, ["walltime", "loss"], on="walltime", vstart=10, vstop=20)` and `POST /runs/table`. Execute `Reader.table` on the data host. Return shared steps and named arrays per run. Preserve inner joins on logging steps, inclusive step/value bounds and exclusive positional stops. A missing column fails that run's table.

### Multiple backends

Allow a mix of paths and URLs, e.g. `Metrics("/scratch/runs", "https://host/team/api")`. Route in the Python client, scoped to each operation. Require strict resolution on every source before routing. Resolve explicit IDs with parallel batched `info` requests across all candidates. Require one owner and confirmed absence elsewhere. Report duplicates, timeouts and unreadable sources before fetching arrays for the affected run. Never combine columns across owners. On disappearance between lookup and read, resolve and retry affected runs once. Group by owner, fetch only needed arrays and restore request order. Compare merged configs once so a key constant within each host can still vary across hosts.

### Direct browser access

Keep the iframe bridge on FBI hosts. For standalone hosts, use allowed cross-origin requests and gate preferences, shares and series on capabilities. Use FBI's raw-column prefetch fallback when series are unavailable. Test mixed hosts, cancellation and highlighting.
