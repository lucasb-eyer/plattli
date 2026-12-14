# Plättli metrics server and Python client

Proposal, 2026-12-14. Based on Plättli `3a85c7d` and Flättlibrettli `d2d8e1b`. The standalone server and Python client remain proposals.

**Build one multi-run Python API in Plättli. Serve it with `plattli-serve` and embed the same routes in `fbi-serve`.** Keep `Reader` as the single-run filesystem API. A notebook with local data should get the same results without starting a server.

## Before the split

Six fixes landed in Flättlibrettli on 2026-12-14. Carry the implementations, API docs and regression tests into the extraction. No Plättli format or `Reader` change was needed.

| FBI commit | Behavior to preserve | Main regression tests |
| --- | --- | --- |
| `73f3020` | Live bundles carry actual logging steps, including irregular tails and hot-only columns. | `test_column_bundle_uses_actual_steps_for_irregular_and_hot_only_columns` |
| `04d10fb` | Structured samples round-trip. Stringified numbers are tagged and failures stay local to each metric. | `test_run_values_preserves_structured_samples_and_isolates_failures` |
| `fdb3323` | Explicit lookups and retries distinguish unreadable runs from missing IDs. | `test_unreadable_archives_are_not_missing_or_batch_fatal`, `test_direct_resolution_surfaces_unreadable_root` |
| `528a4ea` | Numbered ZIP members keep run and metric paths distinct. Disk cache reads follow the bundle metadata. | `test_column_bundle_separates_slashes_in_run_and_metric_names`, `test_metric_disk_cache.js` |
| `a127dba` | Only HTTP URLs decode percent escapes. JSON and dataset calls preserve literal IDs. | `test_run_ids_are_url_decoded_only_at_the_http_boundary`, `test_run_id_segments_are_never_silently_removed` |
| `d2d8e1b` | A new archive takes precedence over a readable indexed directory even when directory metadata was cached. | `test_new_archive_takes_precedence_over_readable_indexed_directory`, `test_new_corrupt_archive_cannot_be_masked_by_indexed_directory` |

**Still open** — freshness for metadata and live columns, complete discovery on I/O failures and resource limits across requests. FBI can still reuse completed responses and metadata for an unchanged path. Keep these separate from the identity fixes.

## What it would feel like

```sh
plattli-serve --dataset /experiments --hidden-dataset /archive --port 1338
```

```python
from plattli.metrics import Metrics

db = Metrics("/scratch/runs")  # or Metrics("http://localhost:1338/api")
runs = db.runs(prefix="sweep/42")
info = db.info(runs)
print(db.what_varies(runs))

latest = db.values(runs, ["loss", "accuracy"])  # index=-1 per metric
for run, samples in latest.items():
    step, loss = samples["loss"]
    print(run, info[run]["config"]["lr"], step, loss)

curves = db.columns(runs, ["loss", "accuracy"])
steps, loss = curves[runs[0]]["loss"]
```

- Start with one source. A path denotes a dataset root. An HTTP(S) URL denotes an API root, preserving any deployment prefix. Both servers support the same client.
- `runs()` returns sorted logical IDs. Apply a segment-aware prefix filter to the returned IDs. Today's `GET /api/runs?prefix=...` limits **hidden discovery only**. Pass `include_hidden=True` explicitly to scan hidden roots.
- Batch methods take explicit run IDs and preserve their order. Empty selections never expand to all runs. `info` returns the current run records. `values` returns independent (step, value) pairs. `columns` returns independent (uint32 steps, NumPy values) pairs. Keep the run dimension for one run. No implicit joining or pandas dependency.
- Raise a batch exception on errors by default, with successful results and errors attached. Offer `errors="collect"` to return `(results, errors)` for heterogeneous sweeps. Key errors by run and, where applicable, metric. Include the source and original error code. A missing metric, a logged null and a failed backend must remain distinguishable.

## Where the code goes

| Owner | Responsibility |
| --- | --- |
| `plattli.metrics` | Dataset index, batch reads, config comparison, client routing and result handling. One reader per run task, shared across that run's requested metrics. |
| `plattli.server` | Metrics HTTP routes, discovery and endpoint docs, compression, TLS and CLI. Use the existing threaded standard-library server. Keep zstd optional, support gzip without extras. |
| Flättlibrettli | Static UI, shares and previews, iframe bridge and browser headers, favorite/hide files, plotting series, expression evaluation, smoothing and Pyodide packaging. |

Start from `flattlibrettli/server.py` in the FBI package. Separate `PlattliIndex` from preferences. Keep visible and lazy roots, archive precedence, duplicate checks, depth, excludes, and prefix rescans. Cache discovery separately from run metadata. FBI passes plain hidden prefixes to the index before the initial scan and updates them on reload or hide changes. Preserve pruning, targeted unhide rescans and nested rules. Explicit reads of hidden IDs still work. Hide rules only affect discovery.

Extract the batch work nested in the run info, sample and bundle handlers. Keep request parsing, HTTP status codes and ZIP assembly outside the local query methods. Preserve the compact archive path that forwards inline sequences and raw i128 bytes without materializing full arrays. Share the read/retry loop and Plättli codecs across the local and transport paths. Avoid round-tripping local arrays through HTTP or ZIP.

### How to embed it

Use composition. For example, the shared part of both entry points could look like this.

```python
dataset = Dataset(roots, hidden_roots=archives, workers=workers)
metrics = MetricsAPI(dataset, hot_tail_metric_budget=4096)
```

Inside FBI's handler, call `metrics.handle(self, method, path, query)` for the shared routes. If it returns `False`, FBI owns the rest of the dispatch. For the series route, call `dataset.map_runs(...)` with FBI's function that computes all series for one open reader. Keep callbacks in process. Clients send data, never Python code.

Construct both objects once per server. Inject them into the existing per-request handler factory. Keep a common response writer for JSON, errors, compression, headers and disconnects.

- `plattli-serve` uses a `BaseHTTPRequestHandler` adapter with only the metrics routes. Unknown paths return 404. There is no static directory or UI build requirement.
- `fbi-serve` keeps its static handler. Delegate metrics routes in process, handle FBI routes locally, reject unknown API paths, then allow static fallback for UI paths. Share the dataset, worker pool and hot-tail policy with FBI's series handler via a small run-batch helper. A refresh must invalidate completed series responses too.
- Keep one `/api` per host. Compose links, capabilities, `/llms.txt`, catalog and `/api/doc/...` from the enabled operations. Load the metric documents from the installed Plättli package. Keep the CLI's dataset, network and worker options common to both entry points.

Subclassing the full server would force FBI to override routing, discovery and static file behavior. Delegation keeps those decisions with the host. Compared with calling a second server over HTTP, embedding avoids a second port, a proxy hop, duplicate scans and a public base class tied to FBI's HTTP lifecycle. A future surface can use Python directly, embed the routes, or just speak HTTP.

Keep the standalone CLI bound to loopback by default. Start with SSH forwarding for remote notebooks and make browser origins opt-in. The API exposes configs and entire archives. The existing TLS flags provide no user login.

### Which routes belong in Plättli?

Keep these existing paths under `/api` on both servers.

| Routes | Semantics |
| --- | --- |
| `GET /runs`, `POST /runs/info` | Discovery and exhaustive per-ID metadata, including per-run metric availability. |
| `POST /runs/values`, `POST /runs/what_varies` | One sample per metric and comparison of stored top-level config keys. |
| `POST /plattli/columns/bundle` | Bulk independent columns with ordered ZIP metadata and per-item errors. |
| `GET /plattli/columns/{values,indices}`, `GET /plattli/files/{run}` | Individual column payloads and streaming existing archives. |
| `POST /refresh`, `POST /cache/drop-runs`, `GET/HEAD /health` | Rescan, invalidate and probe. No writes to run data. |

**Keep `POST /api/runs/series` in FBI.** Its `_xys_arrays` calls `Reader.table`, then applies axis conventions, computed expressions, NaN filtering and binning. It converts object arrays to floats. Both `xys.py` and `metric_expr.py` are also bundled into the browser by `app/build.mjs`. Moving those would couple the server to the plotting worker.

For exact aligned reads, add a separate capability and `POST /api/runs/table` after the basic extraction. For example,

```python
tables = db.table(runs, ["walltime", "loss"], on="walltime", vstart=10, vstop=20)
steps, cols = tables[runs[0]]
```

Call `Reader.table` once per run on the data host. Return one shared step array and named arrays per run using the bundle codecs. Preserve inner joins on logging steps, inclusive step/value bounds and exclusive positional stops. A missing requested column fails that run's table. Never substitute a smoothed series or silently download entire histories for a small window.

## Correctness requirements for the first release

Run the FBI regression fixtures through the local dataset and both HTTP entry points. Compare decoded steps, values, types and errors. A successful HTTP response can still contain incorrect data.

### Live steps — fixed in FBI

When including hot rows and indices, FBI uses `Reader.metric(name, dtype="storage")` to read steps and values together. It advertises explicit uint32 indices even when the stored prefix has a regular cadence. With `include_indices=false`, the member and descriptor are omitted. Preserve compact archive and compacted-only reads.

Decode the ZIP and assert `[2, 4, 9]` for a prefix of 2 and 4 followed by 9, and `[9]` for a hot-only column. Include i128 and step-based value sequences. During extraction, move the check of the private `Reader._run_rows` field behind Plättli's own live-read logic. Test empty tails and compaction races.

### Run IDs and ZIP paths — fixed in FBI

Treat logical IDs as exact strings. Pass `a%2Fb` and `a/b` unchanged through Python and JSON. Decode URL parameters and archive paths once at the HTTP boundary. Reject empty, dot and parent path segments instead of changing the requested ID.

Use distinct ZIP members for each run and metric pair. Run `a` with metric `b/loss` and run `a/b` with metric `loss` must retain different values and steps in one response. Read member paths from `meta.json` in every client, including browser disk cache hits. The numbered paths only identify members within that response.

### Run resolution — explicit reads fixed in FBI

FBI resolves archive and manifest markers directly because the permissive `Reader(path)` probe can mistake a corrupt archive for an absent run. An existing broken archive must take precedence over a stale directory. Preserve one retry for the directory-to-archive transition. Only confirmed absence returns `run_not_found`. Surface inaccessible or corrupt runs as `run_read_failed`, including in mixed batches.

Treat discovery as a hint. FBI rechecks archive markers in the indexed directory's dataset root and only reuses a description for the same resolved path. Test both valid and corrupt archives appearing after indexing while the original directory remains readable. This check happens on resolution, so a completed HTTP cache hit can still bypass it.

During extraction, share the strict lookup logic with Plättli while retaining permissive helpers such as `is_run`. FBI's directory scans can still skip inaccessible directories. Report incomplete discovery separately, test hidden roots and duplicate IDs, and advertise strict resolution before relying on it for multi-source routing.

### Metadata and live column freshness — pending

Once a write is visible to a newly opened reader, the next default `info`, `what_varies`, `values` or `columns` call should reflect it. Compare the same hot-tail mode, including the explicit compacted-only option. Each run is observed independently. Listings still use explicit refresh and row counts remain approximate.

Keep the discovery index. Start without cross-request metadata caching or completed-response reuse for fresh reads. Avoid joining requests that began before a write became visible. Benchmark fresh readers on a representative network filesystem before introducing caching. A manifest hash cannot detect config-only changes or appended rows. Document what `drop-runs` invalidates.

Read a live column ending at step 2, append step 9, then immediately repeat the identical request. Compare its last step and value with `values` and a new reader. Run this without sleeps or cache drops. FBI's current response cache can return step 2 while `values` returns 9.

Prime `info` and `what_varies`, append a metric, then call `finish(config_overrides={"lr": 0.2})` on a run initially matching another at 0.1. Immediately repeat identical requests and a different batch. Check the new metric, updated config and newly varying learning rate. Also test finalization without ZIP and a config-only change.

### Sample encoding — fixed in FBI

FBI advertises `capabilities.run_value_encodings`. Only decode top-level numeric strings tagged with `"encoding": "decimal_int"` or `"encoding": "nonfinite_float"`. Preserve ordinary strings, lists, objects, booleans and null. A metric that cannot be read or encoded returns `column_read_failed` while healthy siblings and other runs still succeed.

Use one mixed batch containing `[1, 2]`, an empty list, a nested object, null, `10**25`, its decimal text, nonfinite floats, a missing metric and a broken column. Verify that the Python client restores the original types and reports the individual failures.

## Concurrency and memory — pending

Use one bounded worker pool per dataset across requests. Submit run reads from outside that pool and cap outstanding work so queued tasks and completed arrays cannot grow unchecked. Close the pool when the dataset shuts down. Keep request order while collecting results.

FBI currently builds whole ZIPs in memory. A worker limit alone cannot bound simultaneous response buffers. Measure peak resident memory, active workers and latency for one large query and several concurrent ones, including a slow or disconnected client. Use the results to decide whether to limit concurrent bundle assembly or spool large responses to disk.

## Multiple backends

Ship this separately once a single source works locally and remotely. The additional constructor arguments opt into routing.

```python
db = Metrics("/scratch/runs", "http://localhost:1338/api", "https://fbi.example/api")
```

Do the merge in the Python client. Each server serves its own roots. No backend registry or permanent assignment of runs to hosts.

1. Discover capabilities once per remote. Require the strict resolution contract on every candidate before selecting an owner. Use parallel batched `info` lookups for explicit IDs across candidates, including IDs absent from visible listings. Treat a listing as a hint. Resolve ownership for the whole run before fetching arrays.
2. One success and all other replies `run_not_found` identifies the owner. All missing means missing. Multiple successes mean possible duplicates. A timeout or read failure leaves ownership uncertain and must surface. Never splice metrics across copies. For a genuine collision, report the sources and let the caller select one with a single-source client.
3. Report multiple confirmed owners as ambiguous. If an owner returns `run_not_found` between lookup and read, resolve the affected IDs once more across all sources. Retry the affected read once. Expose `db.refresh(prefixes=...)` for deliberate rescans. Scope routing to the operation initially. Appended data and config changes can leave the manifest hash unchanged.
4. Group by owner, batch and chunk within each group, then restore input order. Fetch large arrays only from their owner. Default Python reads to including the live tail. For explicit `auto`, carry the total available metric count for distinct runs on that backend across chunks, and report any compacted-only results. Keep FBI's existing automatic budget.
5. Compute `what_varies` once over the merged configs using the same function as the server. Preserve absent keys versus explicit nulls. A field constant on each host can vary across hosts.

## Rollout and checks

**1. Build the local Python API.** Start with `Metrics("/scratch/runs")` and a notebook example. Compare results with direct `Reader` calls. Port the relevant FBI index and read tests. Cover hidden roots, dtype transitions, differing cadences, exact integers, structured samples, partial failures and freshness. Use a shared pool from the start.

**2. Develop the HTTP adapter and remote Python client together.** Run the same cases with `Metrics("http://localhost:1338/api")`. Verify numbered ZIP members, inline sequences, error codes, URL decoding, ordering and live reads. Reuse Plättli's codecs and dtype conversion. Install a wheel in a clean environment and verify that the CLI and docs work without FBI. Measure concurrent requests and memory.

**3. Switch FBI to delegation after parity passes.** Require the new Plättli release and run the HTTP tests against both servers. Carry forward the six fixes above. Verify discovery, compression, disconnects and invalidation. Keep browser cache, series, preferences, UI and share tests in FBI.

**4. Add exact ranged tables.** Test against `Reader.table` locally and remotely. Measure bytes read and transferred for a narrow window. Ship this before multi-source routing.

**5. Ship multi-source routing separately.** Require strict resolution from participating sources. Test a mix of local and HTTP sources, genuine duplicates, a healthy copy alongside an unreadable one, a run moving between lookup and read, an outage and a config key that varies only across hosts. Uncertain ownership must prevent array fetches for that run. Check request counts by host and chunk.

**6. Enable direct browser connections to standalone hosts if wanted.** Embedded FBI already works after step 3. Today `app/src/remote_iframe_fetch.js` expects a bridge on every foreign origin, and `main.js` queries preferences on every backend. Use direct CORS fetch for standalone origins that allow the UI, keep the bridge for FBI hosts, and gate preferences, shares and series by capability. Use `planColumnsByRun` and the worker's existing raw-column fallback for hosts without series. Test a mixed session, including cancellation and highlighting.

The first release ends at step 3. It supports single-source notebooks and other surfaces while keeping the current plotting fast path.
