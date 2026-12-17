# Plättli metrics server and Python client

Revised 2026-12-17 after Part 4. Local multi-run queries are implemented for Plättli v0.25.0. HTTP, FBI delegation, aligned multi-run tables and multi-source routing remain proposals.

**A scheduler or notebook can now poll known runs without scanning the experiment repository.** `Reader` handles one run. `Metrics` handles one dataset, possibly spread over multiple filesystem roots. The [local API](README.md#metricsroot--for-many-run-reads) works on ordinary directories and network mounts.

Next, build the HTTP adapter and remote client together against the same contract. Both servers should embed the same Plättli routes in process. Switching between `plattli-serve` and `fbi-serve` should require changing only the API URL. FBI owns plotting, shares, preferences, browser transport and the UI.

## Delivery order

| Step | Deliverable | Exit check |
| --- | --- | --- |
| 1 | Done. Added `Reader.tail()` independently of the server. | Verified counts, exact values and bounded numeric reads across compaction and archives. |
| 2 | Done. Added local `Metrics` with direct lookup, lazy listing and bounded workers. | Tested with scans forbidden. Compared results and timing with fresh readers. |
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

db = Metrics("/experiments")  # URL support comes in the next phase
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
db.close()
```

- Keep the run dimension and input order even for one run. Empty selections never expand to all runs. Each metric keeps its own logging cadence. `values` returns (step, value) pairs, defaulting to `index=-1`. `columns` returns (uint32 steps, NumPy values) pairs using `Reader`'s standard and storage dtype rules.
- `info` returns config, metric names, approximate maximum rows, export time and manifest hash. `what_varies` compares saved top-level config fields across the entire selection, distinguishing absent keys from explicit nulls.
- Raise `BatchError` with `.results` and `.errors` by default. With `errors="collect"`, return `(results, errors)`. Identify the source, run, metric when applicable, and error code. A logged null is a successful sample.

### Local implementation and HTTP parity

- `plattli.metrics.Metrics` owns one private dataset and its worker pool. A string selects one ID or metric. Iterables preserve first-seen order. The HTTP client should normalize selections before sending unique names to each route.
- `info` uses FBI's keys (`id`, `config`, `metrics`, `rows`, `when_exported`, `version`). Metric names and the version describe the manifest. `what_varies` compares configs directly and returns a map from each varying key to the runs with a value. Compare successful runs together even across chunks.
- Batch errors are ordered records containing `source`, `run`, optional `metric`, `code` and `message`. Invalid IDs, including the empty string, report `invalid_run_id` per run. Invalid dtype arguments fail before any reads, even for an empty selection. Failed runs have no result. A successful run with failed metrics keeps its healthy siblings. Listing errors raise `RunError` with `.code`.
- Tests in `tests/test_metrics*.py` cover the public contract and local resolution, scanning and worker invariants. Parameterize the public cases over local and HTTP implementations in the next phase. Keep filesystem probes and worker instrumentation local to the data host.

### Latest step, value and count from one read

For logging steps `[2, 4, 9]` and values `[1.0, 0.5, 0.25]`, `tail` returns `(9, 0.25, 3)` regardless of the lengths of other columns. Unfiltered `metric(name, idx=-1)` uses the same read and returns just the sample. Both accept keyword-only `dtype` and preserve large integers and JSON by default. Both raise `KeyError` for unknown names and `IndexError` for empty metrics. Map these to `column_not_found` and `index_out_of_range` in batches.

In `plattli/reader.py`, `tail` and `rows` share the calculation of the last step and count. After capturing the hot logs, they find the committed prefix once, then count only newer hot samples. `tail` uses the last such sample, evaluates an inline sequence at the captured position or reads one stored value. A storage transition restarts the whole operation. Calling `rows()` and `metric()` separately can combine different observations.

Regression tests cover overlap, hot-only metrics, unequal cadences, partial trailing rows, raw and inline i128, step-based sequences, explicit indices, ranges and archives. A 100,000-row fixture checks actual read sizes, including seeks inside stored ZIP members. Range metadata, wide hot logs and JSONL can still require scanning. Refresh a live reader for new writes and reopen a replaced archive.

### Reader work completed before extraction

- `3829dcc` makes missing required files fail for finalized directories even under `exclude_hot`. A live metric awaiting first compaction can still have zero committed rows. Verified FBI bundle errors under include, exclude and over-budget auto.
- `d4a7633` preserves one object per JSON observation across compaction. Checked equal-length, ragged and empty lists in full columns, slices, tables and scalar reads, plus a decoded FBI bundle.
- `2a0d228` validates a metric name on first appearance in each hot snapshot. `1c27631` reuses the captured value count and checks the reopened manifest's file identity and timestamps before reusing a parse for an open inline tail.

## Known IDs and discovery

```sh
plattli-serve --dataset /experiments --dataset /scratch --hidden-dataset /archive --maxdepth 3
```

```python
db = Metrics(roots=["/experiments", "/scratch"], hidden_roots=["/archive"], max_depth=3)
runs = db.runs(prefix="sweep/42", include_hidden=True)
```

**Explicit reads.** Resolve each exact ID across all configured roots, even with a warm index. Probe only its candidate paths. This deliberately changes FBI's shortcut for visible hits. Test construction and direct reads with recursive scans forbidden, then repeat with a warm index.

- Apply the same named-archive and directory rules every time. An archive wins over its old live directory. Retry once across finalization even if a column disappears before the old manifest.
- Multiple owners are ambiguous. Report `run_read_failed` for an unreadable candidate even alongside a valid copy. Only confirmed absence everywhere means `run_not_found`. Keep permissive format probes such as `is_run` separate.
- When a move is detected, remove the obsolete visible entry. Never insert a hidden path into the visible map. Recheck a suspected duplicate against current locations before reporting it.

**Discovery.** The local index stores only visible IDs. It is built on the first listing or explicit refresh. Scan hidden roots only for hidden-inclusive listings. Match the CLI's roots, depth default (2) and exclusions locally. Raw manifests, nested `plattli/` directories and named archives are discoverable. The remote server will own its root configuration. Depth, exclusions and hides govern discovery. Explicit IDs remain readable. FBI supplies hidden prefixes before the first scan and on preference changes. Preserve nested rules, pruning and targeted rescans on unhide.

`runs()` returns sorted IDs. Filter both visible and hidden results on path segment boundaries. FBI's current HTTP `prefix` only restricts hidden discovery. `db.refresh(prefixes=...)` rescans selected subtrees. Targeted scans must stop at ancestor runs just like full scans. Report incomplete scans and never present a partial index as a complete listing.

## Hot rows and freshness

- Python sample, tail, column and future table reads default to `hot_tail="include"`. Send it explicitly over HTTP. `Reader.tail` respects the reader's `exclude_hot` setting. Counts always describe the returned view. FBI can keep its viewer default of `auto`. An excluded hot-only metric has an empty column and no latest sample.
- For explicit `auto`, sum the manifest metric counts once across distinct selected runs on each source **before chunking**. Pass the same `hot_metric_count` on every chunk to the existing budget policy. Skip that planning work for explicit include or exclude. Local single-run auto resolves against the already opened manifest. Multiple runs use a separate bounded planning pass. The default budget is 4096 metrics, inclusive. Test one large request and multiple small chunks on both sides of the budget.
- Use `X-Plattli-Hot-Tail` for the resolved policy on sample and bundle responses. Expose it as `results.hot_tail[run]` on the Python result mapping. `exclude` means recent rows may be missing. Determining whether any were actually omitted would require reading the skipped logs.

**Freshness guarantee.** Once a completed write is visible to a newly opened reader, the next Python call with the same tail policy should see it. This covers `info`, `what_varies`, `values`, `tail` and `columns` through every backend. Each run is read independently. No atomic snapshot across writers is promised.

Open one reader per run task and share it across that run's metrics. Keep the listing index. Start fresh reads without persistent metadata caches, completed-response reuse or joining requests that began before the write. A manifest hash cannot establish freshness. Reopening a replaced archive is required even when the path and hash are unchanged. Retain `refresh` for discovery and `drop-runs` for targeted invalidation. For retained caches such as FBI series, advance a generation on invalidation so earlier work cannot be joined or republished after the reset.

### Required lifecycle tests

All seven cases pass locally in `tests/test_metrics_lifecycle.py`. For each adapter, prime the relevant operations, change the data, then repeat identical calls immediately. On FBI `d2d8e1b`, resuming at step 4 reproduced the failure. The sample returned step 4 while the bundle still ended at 9 and `info` returned the old config. Use barriers for overlapping requests and avoid sleeps or manual cache drops to make fresh reads pass.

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

Local datasets share one pool across callers with at most `W` outstanding tasks. Polls and metadata reads refill the pool as each task finishes and return results in request order. Scans and column batches run one batch at a time, consuming results in order with at most `max(1, W - 1)` slots. Single-item calls and `workers=1` run inline under the same limit.

For HTTP, retain this pool and add **one ZIP response at a time per server** for column bundles and FBI series. This is a conservative starting limit to benchmark. Acquire the slot before submitting bulk work and release after delivery or disconnect. Bound outstanding bulk tasks to `max(1, W - 1)` and consume results incrementally in request order. With at least two workers, leave one available for short reads. Avoid retaining completed arrays in a list of futures. Close the pool on shutdown.

Test with a blocked large download and a second queued bundle. A small tail query must finish before the first download is released. Also block bulk computation and check that the tail can run. Verify cleanup on cancellation. One response can still be large. Measure peak resident memory through assembly, compression and slow delivery before deciding whether to spool ZIPs to disk.

### Part 4 local batch results, 2026-12-17

Python 3.14.10, NumPy 2.4.1, read-only mounts and 28 observations per run. The driver checked run order, steps, values and counts where applicable. Times exclude process startup and mounting. Compare implementations within each experiment. The network changed between experiments.

| Eight live runs, serial `72756a3` → eight workers | tmpfs | SSHFS | WebDAV | NFSv4.2, reused |
| --- | ---: | ---: | ---: | ---: |
| `tail` | 1.37 → 4.03 ms | 4.02 → 0.86 s | 1.09 → 0.29 s | 2.06 → 4.55 ms |
| `values` | 1.09 → 3.11 ms | 4.06 → 0.83 s | 1.04 → 0.29 s | 1.25 → 3.29 ms |
| `columns` | 1.37 → 4.34 ms | 4.84 → 1.37 s | 1.39 → 0.49 s | 1.53 → 5.21 ms |

Medians of three alternating pairs after warmup, before review fixes. When data was cached, scheduling cost more than the saved I/O. With `workers=1`, five additional pairs gave 1.36 → 1.39 ms on tmpfs and 1.84 → 1.90 ms on reused NFS for `tail`. The wide 12,000-metric run peaked at about 44 MiB of Python process RSS with auto and 95 MiB with include. Auto returned three compacted observations, include returned all 28.

### NFS follow-up on a stable connection

**Refill short polls as reads finish.** Waiting for the first submitted read left workers idle when only some IDs required network I/O. On NFSv4.2, each poll below selected 180 previously read runs with a manifest in `run/` (flat) and 20 new runs with the same data under `run/plattli/` (nested). Each trial issued 40 NFS reads. The result order stayed the same.

| Placement of the 20 new IDs | Wait for oldest | Refill on completion |
| --- | ---: | ---: |
| Every tenth ID | 6.55 s | 1.15 s |
| Randomized within each pair | 4.83 s | 1.29 s |

Medians of five alternating pairs per ordering, eight workers. The fraction of worker time spent inside run reads, including I/O, rose from 27% to 86% on average for randomized selections. A regression test pauses the first of four runs with two workers and checks that the last can finish before the first resumes.

**Keep strict resolution.** We measured the client's NFS operations in `/proc/self/mountstats` with sample reads disabled. On a fresh mount, both FBI and Plättli needed five `LOOKUP` calls per flat run and seven per nested run, plus one shared parent lookup. Each resolver got 100 separate IDs per layout. Ten repeated passes over all 200 IDs per layout issued zero `LOOKUP` calls. After several idle minutes, both resolvers revalidated 100 flat runs with 100 `GETATTR` calls each and no `LOOKUP` calls. Counting local path probes overstates the network cost of checking archive precedence and symlinks.

| Repeat `tail` on 200 IDs, eight workers | Direct FBI lookup + `Reader.tail` | `Metrics`, wait for oldest | `Metrics`, refill on completion |
| --- | ---: | ---: | ---: |
| tmpfs | 128 ms | 140 ms | 149 ms |
| SSHFS | 7.46 s | 6.37 s | 7.65 s |
| WebDAV | 6.30 s | 6.32 s | 6.34 s |
| NFSv4.2, flat | 140 ms | 161 ms | 163 ms |
| NFSv4.2, nested | 165 ms | 219 ms | 196 ms |

Medians of 21 rounds on tmpfs and reused NFS, five on each FUSE mount, with trial order shuffled. FBI's reference uses an ordinary thread pool without HTTP or discovery. Both `Metrics` variants check ownership, limit outstanding work and report partial errors. The gain comes from mixing fast and slow reads. Uniform cached reads still pay for scheduling.

SSHFS was noisy. In a separate eight-pair comparison alternating the two schedulers, medians were 5.42 → 5.61 s and means were 5.81 → 5.84 s. There was no consistent improvement on SSHFS.

On independent fresh NFS mounts, polling the 200 flat IDs took 8.15 and 8.50 s with the old scheduler, 8.93 and 7.72 s with the new one. Trial order reversed for the second pair. Each pass issued 1,201 lookups and 400 reads. Server caches were left intact.

For consistently cached data, try `workers=1`. Eight serial passes took a median 27 ms on tmpfs and 69 ms on reused NFS. The first serial NFS pass still took 7.67 s, with 375 attribute checks. Keep eight workers by default.

When the HTTP adapter is ready, repeat both fixed and changing selections against a server next to the data. Keep the local baseline and HTTP trial on the same connection and record cache state and peak memory.

### Reader baseline and benchmarks

On 2026-12-16, the polling benchmark read identical synthetic runs on local tmpfs and three read-only mounts of one VPS directory. Each run had three compacted float32 observations for the requested metric and 25 dense hot rows. Every read opened a fresh `Reader` for a known path. The harness checks step 27, the exact value and, when requested, 28 observations. Excluding hot rows returns step 2.

| Latest sample, one of 12,000 metrics | Local tmpfs | SSHFS | WebDAV | NFSv4.2 |
| --- | ---: | ---: | ---: | ---: |
| Original reader, `v0.23.0` | 877 ms | 1.61 s | 1.43 s | 851 ms |
| After both fixes and optimizations, `1c27631` | 149 ms | 749 ms | 636 ms | 151 ms |

| Latest sample from each of 200 runs | Local tmpfs | SSHFS | WebDAV | NFSv4.2 |
| --- | ---: | ---: | ---: | ---: |
| Original, sequential, first pass | 46 ms | 49.31 s | 19.43 s | 41.74 s |
| Original, eight workers, first pass | 164 ms | 6.95 s | 10.55 s | 6.97 s |
| Original, eight workers, reused mount | 150 ms | 5.04 s | 8.39 s | 778 ms |
| Updated, eight workers, reused mount | 149 ms | 4.85 s | 6.26 s | 203 ms |

The sequential sweep is a single observation. Other cells are medians of three trials. First passes used fresh client mounts. The wide case had one warmup pass. No server caches were flushed. Timings exclude mounting and Python startup. These are separate runs. The individual commit messages report paired comparisons.

**NFS cache state matters.** With a fresh NFS mount the updated eight-worker sweep still took 6.95 s. The three passes on a reused mount took 2.43 s, 203 ms and 183 ms. Report both conditions when testing dashboard polling. Static fixtures do not test freshness after a live write.

- Python 3.14.10, NumPy 2.4.1. All mounts ran through SSH. SSHFS 3.7.7 used a 20-second directory cache. WebDAV used rclone 1.76.0 with a five-minute directory cache, polling disabled and VFS disk caching off. Both had one-second attribute timeouts. The server used rclone 1.60.1-DEV for SFTP and WebDAV and native Linux NFSv4.2 over TCP with normal client caching and 128 KiB reads.
- On every filesystem the wide latest read now reads 1,009,826 manifest bytes instead of 1,514,739. It still processes a 4,546,140-byte hot log. Python bytes read include filesystem cache hits. A single batched request served near the data could avoid moving those bytes across the network.

### Latest sample and exact count

The following medians compare `v0.23.1` calling `metric(idx=-1)` then `rows` on the same fresh reader with one `tail()` call. Each run was checked for the expected step, value and count. Same fixtures and mount settings as above, with alternating trial order and one warmup per method on reused mounts.

| Workload, before → after | Local tmpfs | SSHFS | WebDAV | NFSv4.2 |
| --- | ---: | ---: | ---: | ---: |
| One metric of 12,000, 25 hot rows | 163 → 163 ms | 794 → 776 ms | 872 → 888 ms | 162 → 163 ms |
| 200 live runs, eight workers | 139 → 111 ms | 5.15 → 4.50 s | 6.28 → 6.31 s | 162 → 129 ms |
| One finalized float32 metric, 20,000 explicit steps | 92 → 65 µs | 193 → 130 ms | 172 → 100 ms | 121 → 90 µs |

Four pairs for wide reads, six for the finalized column, four for the sweep on SSHFS and WebDAV and eight on tmpfs and NFS. With **fresh NFS mounts** for every sweep, four pairs gave 6.31 → 6.25 s (32 runs/s). Reusing the mount gave 1,234 → 1,552 runs/s. On the small finalized column, each local and warm NFS trial averaged 50 opens.

- Per live run, successful opens fell from five to four, explicit stats from four to three and descriptor stats from four to three. Wide reads still processed 5,555,966 bytes and peaked around 91 MiB of Python process RSS with either method. The hot log dominates this case.
- On the finalized column, successful opens fell from five to three. One four-byte index and one four-byte value suffice. On Python 3.11, seeking inside stored ZIP members used to read the entire prefix. For the archived version of the same run, bytes read by Python including archive metadata fell from 320,485 to 409. Python 3.14 already had efficient seeks (501 → 409 bytes).

Next, compare a batch served beside the data with direct mounted reads. Vary the worker count for each environment and distinguish fresh mounts from repeated polling.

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
