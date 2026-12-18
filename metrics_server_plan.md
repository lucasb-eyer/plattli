# Plättli metrics server and Python client

Revised 2026-12-18 after implementing Part 8. Plättli v0.25.0 added local multi-run queries and v0.26.0 added the standalone server and HTTP client. FBI embeds the same API as of `0565937`. Plättli v0.26.1 fixed range selection in `Reader` and v0.27.0 added aligned tables.

**A scheduler or notebook can poll known runs without scanning the experiment repository.** `Reader` handles one run. [Metrics](README.md#metricsroot--for-many-run-reads) queries one or more datasets on disk or via [HTTP](README.md#remote-datasets). A dataset can span multiple filesystem roots.

**Part 8, [multiple backends](#multiple-backends), is ready for v0.28.0.** The Python client routes reads across independent datasets using existing endpoints. Direct browser access to standalone hosts remains optional.

## Delivery order

| Step | Deliverable | Exit check |
| --- | --- | --- |
| 1 | Done. Added `Reader.tail()` independently of the server. | Verified counts, exact values and bounded numeric reads across compaction and archives. |
| 2 | Done. Added local `Metrics` with direct lookup, lazy listing and bounded workers. | Tested with scans forbidden. Compared results and timing with fresh readers. |
| 3 | Done. Added `plattli-serve` and `Metrics(url)`. | Verified local and HTTP parity, live updates, partial errors, slow downloads and an installed wheel without FBI. Measured the server beside the data. |
| 4 | Done in Part 6. FBI delegates metrics in process. | Verified client parity on both servers, browser refresh with disk caches and the plotting fast path. This completes v1. |
| 5 | Done in Part 7. Added aligned `table()` locally and over HTTP. | Verified against `Reader.table` and measured host reads and response sizes for narrow windows. |
| 6 | Done in Part 8. Added multi-source routing. | Verified scattered bulk reads, duplicate owners, partial outages, moves and cross-source comparison. |
| 7 | Optionally connect FBI's browser directly to standalone hosts. | Test a mixed session without requiring an iframe on Plättli hosts. |

## Python API

```python
from plattli import Reader
from plattli.metrics import Metrics

with Reader("/experiments/sweep/42") as r:
    step, value, count = r.tail("train/loss")

db = Metrics("/experiments")  # or Metrics("http://127.0.0.1:8080/api")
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
tables = db.table(runs, ["train/loss", "eval/accuracy"], on="walltime", vstart=10, vstop=20)
steps, columns = tables["sweep/42"]
db.close()
```

- Keep the run dimension and input order even for one run. Empty selections never expand to all runs. Each metric keeps its own logging cadence. `values` returns (step, value) pairs, defaulting to `index=-1`. `columns` returns (uint32 steps, NumPy values) pairs using `Reader`'s standard and storage dtype rules.
- `info` returns config, metric names, approximate maximum rows, export time and manifest hash. `what_varies` compares saved top-level config fields across the entire selection, distinguishing absent keys from explicit nulls.
- Raise `BatchError` with `.results` and `.errors` by default. With `errors="collect"`, return `(results, errors)`. Identify the source, run, metric when applicable, and error code. A logged null is a successful sample.

### Local implementation and HTTP parity

- Local `Metrics` owns a dataset and its worker pool. A string selects one ID or metric. Iterables preserve first-seen order. The remote client sends unique names, up to 256 distinct runs per request by default. A single-source transport failure raises `RunError`. Multi-source batches report affected runs individually.
- `info` uses FBI's keys (`id`, `config`, `metrics`, `rows`, `when_exported`, `version`). Metric names and the version describe the manifest. `what_varies` compares configs directly and returns a map from each varying key to the runs with a value. Compare successful runs together even across chunks.
- Batch errors are ordered records containing `source`, `run`, optional `metric`, `code` and `message`. Invalid IDs, including the empty string, report `invalid_run_id` per run. Invalid dtype arguments fail before any reads, even for an empty selection. Failed runs have no result. Independent reads keep successful metrics. A failed column or selector metric drops that run's table. Listing errors raise `RunError` with `.code`.
- Public cases in `tests/test_metrics*.py` run locally and over loopback HTTP. The `metrics_server` fixture starts a server under `/team/api`. FBI CI replaces this fixture with its own server. After tagging Plättli v0.28.0, advance the FBI CI pin from v0.26.0 and include `test_metrics_table.py` and `test_metrics_sources.py` in its suite. Filesystem probes and worker instrumentation stay local to the data host.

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

**Discovery.** The local index stores only visible IDs. It is built on the first listing or explicit refresh. Scan hidden roots only for hidden-inclusive listings. Match the CLI's roots, depth default (2) and exclusions locally. Raw manifests, nested `plattli/` directories and named archives are discoverable. The server owns its root configuration. Depth, exclusions and hides govern discovery. Explicit IDs remain readable. FBI should supply hidden prefixes before the first scan and on preference changes. Preserve nested rules, pruning and targeted rescans on unhide.

`runs()` returns sorted IDs. Filter both visible and hidden results on path segment boundaries. FBI's current HTTP `prefix` only restricts hidden discovery. `db.refresh(prefixes=...)` rescans selected subtrees. Targeted scans must stop at ancestor runs just like full scans. Report incomplete scans and never present a partial index as a complete listing.

## Hot rows and freshness

- Python sample, tail, column and table reads default to `hot_tail="include"`. Send it explicitly over HTTP. `Reader.tail` respects the reader's `exclude_hot` setting. Counts always describe the returned view. FBI can keep its viewer default of `auto`. An excluded hot-only metric has an empty column and no latest sample.
- For explicit `auto`, sum the manifest metric counts once across distinct selected runs on each source **before chunking**. Pass the same `hot_metric_count` on every chunk to the existing budget policy. Skip that planning work for explicit include or exclude. Local single-run auto resolves against the already opened manifest. Multiple runs use a separate bounded planning pass. The default budget is 4096 metrics, inclusive. Test one large request and multiple small chunks on both sides of the budget.
- Use `X-Plattli-Hot-Tail` for the resolved policy on sample and bundle responses. Expose it as `results.hot_tail[run]` on the Python result mapping. `exclude` means recent rows may be missing. Determining whether any were actually omitted would require reading the skipped logs.

**Freshness guarantee.** Once a completed write is visible to a newly opened reader, the next Python call with the same tail policy should see it. This covers `info`, `what_varies`, `values`, `tail`, `columns` and `table` through every backend. Each run is read independently. No atomic snapshot across writers is promised.

Open one reader per run task and share it across that run's metrics. Keep the listing index. Start fresh reads without persistent metadata caches, completed-response reuse or joining requests that began before the write. A manifest hash cannot establish freshness. Reopening a replaced archive is required even when the path and hash are unchanged. Retain `refresh` for discovery and `drop-runs` for targeted invalidation. For retained caches such as FBI series, advance a generation on invalidation so earlier work cannot be joined or republished after the reset.

### Required lifecycle tests

All seven cases pass locally and over HTTP in `tests/test_metrics_lifecycle.py`. For each adapter, prime the relevant operations, change the data, then repeat identical calls immediately. On FBI `d2d8e1b`, resuming at step 4 reproduced the failure. The sample returned step 4 while the bundle still ended at 9 and `info` returned the old config. Use barriers for overlapping requests and avoid sleeps or manual cache drops to make fresh reads pass.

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

Construct one local `Metrics` and one `plattli.server.MetricsAPI(db, prefix="/api", operations=None)` per server. The host owns both. Use `make_server(api)` for standalone HTTP. A host with its own adapter passes method, raw path, query string and body bytes to `api.dispatch()`. Keep its context open until the adapter has sent the status, headers and payload (bytes or file). The adapter owns sockets, compression and disconnects. Local calls skip HTTP and bundle serialization.

A host can mount a prefix and select operations. `api.describe()` and `api.documentation()` reflect the enabled routes. Tests verify that disabled operations are unreachable and absent from discovery. Leave framework-specific adapters to their consumers.

`plattli-serve` exposes the full metrics API at `/api` by default. Preserve these paths relative to the API root when embedding in FBI.

| Routes | Responsibility |
| --- | --- |
| `GET /runs`, `POST /runs/info`, `POST /runs/what_varies` | Listing, metadata and stored config comparisons. Chunked comparisons and auto planning request just `config` or `metric_count` from the info route. |
| `POST /runs/values` | Independent samples. `include_count=true` requires `index=-1` and uses `Reader.tail`. The client requests `include_dtype` for storage-aware casts. |
| `POST /plattli/columns/bundle` | Ordered ZIP metadata, independent columns and per-item errors. |
| `POST /runs/table` | Aligned, ranged reads. One step array and named columns per run, or one error. |
| `GET /plattli/columns/{values,indices}`, `GET /plattli/files/{run}` | Individual payloads and streaming existing archives. |
| `POST /refresh`, `POST /cache/drop-runs`, `GET/HEAD /health` | Discovery maintenance, invalidation and liveness. |

`plattli-serve` uses the standard threaded HTTP server with a `BaseHTTPRequestHandler` adapter and has no UI files. Keep loopback as default, optional TLS, opt-in browser origins, gzip and optional zstd. The API exposes configs and entire archives. The TLS flags provide no user login. Use SSH forwarding for remote notebooks by default.

FBI delegates in process and rejects unknown API paths before static fallback. It composes discovery, the catalog, endpoint docs and `/llms.txt` with the installed Plättli package. Plot series, expressions, smoothing, shares, previews, preferences, iframe transport and the UI stay in FBI. Series reuse the dataset's worker pool and a short retry cache. Exact Python reads bypass plotting conversions. Checked refresh, rewind and switching sources with Chromium, Pyodide, disk caching and the iframe bridge in Part 6.

**CI contract.** Maintain one parameterized client suite in Plättli. Run it locally and over loopback against `plattli-serve`. In FBI CI, use the same suite from the matching Plättli revision against `fbi-serve` on identical fixtures. Change only the URL for remote cases. Compare every public operation, defaults, ordering, dtypes, values, counts, policy and errors. Add future methods to the suite as they ship. Keep FBI out of Plättli's runtime dependencies.

## Resource limits and measurement

Local datasets share one pool across callers with at most `W` outstanding tasks. Polls and metadata reads refill the pool as each task finishes and return results in request order. Scans, column batches and table batches run one batch at a time, consuming results in order with at most `max(1, W - 1)` slots. Single-item calls and `workers=1` run inline under the same limit.

HTTP shares this pool. `MetricsAPI` allows **one column or table ZIP response at a time** from assembly through delivery or disconnect. It consumes runs in request order as they finish. With at least two workers, the batch leaves one available for short reads. FBI series share `api.bulk_slot`. Tests hold a ZIP open, queue a second and verify that a poll still completes.

### Part 7 aligned reads, 2026-12-18

`Metrics.table(runs, metrics, on="step", ...)` returns `(steps, {name: values})` for each successful run. The data host calls `Reader.table` once per run. With the default `on`, position slices apply to the intersection. With a named metric, select its rows first and align the outputs to them. That metric can be omitted from the output. Step and value bounds are inclusive. A positional stop is exclusive. Missing columns fail the affected table. Missing storage reports `table_read_failed` for directories and archives alike. A concurrent finalization still reopens the archive. An empty intersection succeeds with typed empty arrays.

The server sends one shared uint32 step vector. It checks sequences against the actual joined data before reusing compact encoding. Gaps can turn a row-linear sequence into irregular values. Numeric members use exact storage types, including signed i128. The client applies per-column dtype choices after alignment. Discovery advertises `run_table`. Only upgrading the installed Plättli package is needed to enable this on an FBI server from Part 6.

**Mobile connection, fresh pairs after 08:40 Zürich.** All comparisons below used alternating order on this connection. Earlier network measurements belong to separate sessions. Python 3.14, nine workers, zstd. Each trial checked steps, dtypes and values. In the first four rows HTTP was on loopback with the indicated storage. In the last two the server ran beside the data on Riesling, reached over SSH.

The run logged walltime and loss every step for 20,000 steps and accuracy every fifth step. Selecting walltime 4750 through 4799.75 returned loss and accuracy at 40 shared steps. Compared with fetching all three columns and aligning locally, the ZIP body shrank from 177,020 to 877 bytes before compression and about 146,845 to 618 bytes on the wire. Traced value reads fell from 176,000 to 1,872 bytes, including 28 four-byte probes of the monotonic time column.

| Median end-to-end ms | Pairs | Full columns then client join | Server table |
| --- | ---: | ---: | ---: |
| tmpfs | 13 | 3.84 | 2.89 |
| Reused NFSv4.2 | 9 | 6.42 | 5.19 |
| SSHFS | 3 | 595 | 723 |
| WebDAV | 3 | 240 | 617 |
| Remote HTTP | 9 | 92 | 93 |
| Remote HTTP repeat | 15 | 244 | 99 |

**Prefer serving beside the data.** Remote seeks can cost more than reading these small files sequentially. A five-pair WebDAV recheck took 480 ms selecting by time and 251 ms selecting the same rows by known steps. Mobile round-trip times varied widely, including a 1.86 s table request in the second remote series. The transfer reduction was consistent.

For a separate 200-row window near the end of 20,000 explicitly indexed samples, the server returned about 730 compressed bytes versus 105,893 for the full column. A step range read 800 bytes of values but still scanned the explicit index. A single-column position slice read 800 value and 804 index bytes. Value filters without monotonic metadata can still scan the whole column.

Verified the installed wheel, both HTTP hosts and the same local client tests. The FBI fixture passed all 35 remote cases, including rejection of nonfinite JSON while preserving numeric NaNs. No benchmark harness or credentials are part of the package.

### Part 5 HTTP results, 2026-12-17

The same home connection carried read-only mounts and HTTP over SSH. Local Python 3.14.10 and NumPy 2.4.1, remote Python 3.14.4 and NumPy 2.3.5 on one vCPU. Eight workers. Times include client decoding. Static live runs have three compacted observations and 25 hot ones. Checked results on every trial. No server caches were flushed.

| Median ms | tmpfs | Loopback HTTP | SSHFS | WebDAV | Reused NFSv4.2 | Remote HTTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Poll 200 runs | 168 | 164 | 4,648 | 6,340 | 231 | 293 |
| Poll 90 repeated and 10 new IDs | 87 | 83 | 2,522 | 3,283 | 904 | 154 |
| Fetch 24 live columns | 21 | 28 | 933 | 1,024 | 33 | 67 |
| Read eight configs with `info` | 3.1 | 5.2 | 212 | 180 | 4.9 | 49 |
| Poll one metric out of 12,000 | 153 | 145 | 574 | 380 | 150 | 931 |
| Fetch 20,000 finalized rows | 0.30 | 4.4 | 214 | 123 | 0.53 | 80 |

Seven trials after one warmup, five for changing selections after priming 100 runs. Three trials per case on each FUSE mount. On a fresh client mount the first 200-run NFS poll took 10.28 s (1,201 lookups and 400 reads). The first remote HTTP poll took 334 ms. Both are single observations.

**Batch known IDs.** One 200-run poll sent 2,582 HTTP bytes including request headers and received a 622-byte zstd body. Forcing 32-run chunks took 634 ms over seven requests. With `auto`, planning added another seven requests for 996 ms total. Medians of three trials. Keep the default 256 runs per request. With one worker the same 200-run poll took 272 ms remotely and 26 ms on tmpfs over five trials.

**Wide live logs still cost CPU.** Reading one metric on the remote host directly took 912 ms, close to 931 ms over HTTP with a 76-byte response body. Explicit `auto` took 156 ms but returned only the three compacted rows. Keep live reads enabled by default. Investigate the cost of processing the wide hot log separately.

**A slow download leaves room for polls.** Paused a 16 MiB float32 transfer after the first KiB on loopback. A second ZIP stayed queued while eight polls finished. Repeated twice each for completion and disconnect with identity, gzip and zstd. All 96 polls took under 1.5 ms each. Median time to first payload was 17, 501 and 42 ms respectively. Peak server RSS was 92, 103 and 108 MiB. The limit bounds concurrent bundles. Memory still scales with the size of one bundle.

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

## Multiple backends

Pass each independent source as a positional argument. Use `roots=[...]` for one local dataset with several roots. Construction makes no HTTP requests. This sweep spans two hosts and a local directory.

```python
with Metrics("/scratch", "https://a/api", "https://b/api") as db:
    ids = ["sweep/42", "sweep/43", "sweep/44"]
    curves = db.columns(ids, ["loss", "lr"])
    aligned = db.table(ids, ["loss", "lr"])
    varying = db.what_varies(ids)
```

**One pass by default.** Send the actual query to every source concurrently, including bulk columns and tables. A separate ownership check would add a round trip to the common case of a sweep spread across sources. Each source receives the requested IDs and metric names. `what_varies()` fetches configs and compares successful runs across all sources and chunks. Return results in input order with per-run `.hot_tail`. The listing is a sorted union and never decides ownership.

- Only a run-level `run_not_found` confirms absence. A missing metric or failed table still identifies an owner. Reject duplicates with `ambiguous_run`, even if that means discarding data transferred twice. An unreadable run or unavailable source prevents choosing another copy.
- A failed HTTP request leaves completed chunks intact and reports `request_failed` for the failed and unsent IDs on that source. The next plain-ID call checks all sources again.
- Each source applies its own live-row budget to readable IDs before merging. A duplicate can count on both sources. Chunked HTTP reads with explicit `hot_tail="auto"` still use the existing count pass to keep the policy consistent across chunks. Routing adds no ownership probe.

For repeated reads, `runs = db.resolve(ids)` pins sources on this client using validated manifests or HTTP metric counts. All six queries read fresh data. Resolve again to detect moves and new copies.

#### Scattered bulk reads, 2026-12-18

The v0.28.0 client against four independent v0.27.0 loopback servers, eight workers per server. Each successive run belongs to the next server. Four float32 metrics per run, 2,048 steps at cadences 1, 1, 2 and 4. Columns read the full history. Tables select the last 256 steps, giving 64 aligned rows. Median ms including decoding over nine shuffled rounds after warmup, validating run order, steps, dtypes and values. The last column excludes initial resolution.

| Runs | Operation | Count then read | One pass | Already resolved |
| ---: | --- | ---: | ---: | ---: |
| 40 | Columns | 48 | 41 | 31 |
| 40 | Table | 46 | 41 | 28 |
| 320 | Columns | 293 | 251 | 182 |
| 320 | Table | 300 | 248 | 189 |

At 320 runs with 256 IDs per chunk, the methods used 12, 8 and 4 HTTP requests respectively. One pass beat probing first in all nine column rounds and eight of nine table rounds. The 960 misses added about 0.25% to column response bytes and 2.1% to table bytes compared with known owners. The cost of a miss for columns grows with the number of requested metrics.

As a single-source check, both the v0.27.0 and candidate clients queried all 320 runs on one v0.27.0 loopback server. The respective median times across nine shuffled rounds were 187 and 187 ms for info, 320 and 317 ms for tail, 358 and 375 ms for columns, and 491 and 479 ms for tables.

#### Routing measurements, 2026-12-18

Client prototypes on v0.27.0 using one local dataset and one `plattli-serve` on Riesling over SSH, eight workers each. Synthetic data, warm filesystems, shuffled order within each round, one discarded warmup. Median elapsed ms including client decoding. The last column measures a subsequent read after resolution. The one-pass strategy sends the actual query to both sources, including for the bulk comparison.

| Operation | Rounds | Full info then read | Count then read | One pass | Already resolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live tail, one remote run with 128 metrics | 9 | 177 | 192 | 120 | 87 |
| Live tail, 8 local and 8 remote runs with 128 metrics each | 9 | 292 | 373 | 170 | 185 |
| Live tail, 100 local and 100 remote one-metric runs | 7 | 378 | 322 | 189 | 192 |
| Compacted tail, one remote run with 12,000 metrics | 9 | 714 | 615 | 281 | 312 |
| Last 200 rows of one remote 20,000-row column via table | 9 | 172 | 156 | 79 | 72 |

For the 12,000-metric run, switching from full info to a count reduced the probe alone from 10,883 response bytes to 41 and from 404 to 305 ms. Full info also fails on a readable run without a config. The count probe still opens and validates the manifest. On local tmpfs this took 33 ms of which 27 ms went to metric-name validation. Checking paths alone accepted a corrupt ZIP and a malformed manifest. For small runs network jitter dominated differences between probe formats. On the mixed 16-run sweep, one-pass beat count then read in all nine rounds. Reading known owners while concurrently probing the other sources took 176 ms and required two HTTP calls versus one for the 170 ms one-pass read.

**Five consecutive calls, including initial resolution.** Median total ms across five shuffled rounds. The four-host case used four independent loopback servers, each owning 50 runs. Compare methods within each row.

| Workload | Full info each time | Count each time | One pass each time | Resolve once |
| --- | ---: | ---: | ---: | ---: |
| Tail, only the local source owns the run | 389 | 396 | 356 | 100 |
| Tail, 8 local and 8 remote runs | 1,580 | 1,634 | 967 | 1,001 |
| Table, last 200 remote rows | 788 | 716 | 385 | 477 |
| Tail, 200 runs across four loopback hosts | 412 | 343 | 284 | 207 |

Resolving once helps most when it skips hosts or many misses. Both one-pass and pinned polling still contact the remote host for a mixed batch.

## Remaining work

### Direct browser access

Keep the iframe bridge on FBI hosts. For standalone hosts, use allowed cross-origin requests and gate preferences, shares and series on capabilities. Use FBI's raw-column prefetch fallback when series are unavailable. Test mixed hosts, cancellation and highlighting.
