"""Concurrent reads across independent local and HTTP datasets."""

from collections import defaultdict

from ._dataset import RunError
from ._workers import _Workers
from .metrics import Metrics, _Resolved, _Results, _is_url


class _Sources:
    def __init__(self, roots, local, http):
        self.clients = []
        # Bulk calls reserve one slot for polls. Keep source tasks separate
        # from the per-run pools they wait on.
        self.workers = _Workers(min(8, len(roots)) + 1)
        try:
            for root in roots:
                self.clients.append(Metrics(root, **(http if _is_url(root) else local)))
            if len({db._source for db in self.clients}) != len(self.clients):
                raise ValueError("Expected distinct metric sources")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.workers.close()
        for db in self.clients:
            db.close()

    def runs(self, prefix, include_hidden):
        def listing(db):
            return db.runs(prefix, include_hidden=include_hidden)

        return sorted(set().union(*self.workers.map(listing, self.clients, bulk=True)))

    def refresh(self, prefixes):
        from ._discovery import _prefixes

        if prefixes is not None:
            prefixes = _prefixes(prefixes)
        for _ in self.workers.map(lambda db: db.refresh(prefixes), self.clients, bulk=True):
            pass

    def read(self, runs, query, *, bulk=False):
        """Use the actual query as the ownership check, including bulk reads."""
        def read_source(job):
            db, ids = job
            try:
                return query(db, ids)
            except RunError as exc:
                # A request failure cannot confirm absence on this source.
                return {}, [dict(source=db._source, run=r, code="request_failed", message=str(exc)) for r in ids]

        pinned = isinstance(runs, _Resolved)
        if pinned:
            groups = defaultdict(list)
            for run, source in runs._owners.items():
                groups[source].append(run)
            jobs = [(db, groups[db._source]) for db in self.clients if db._source in groups]
        else:
            jobs = [(db, runs) for db in self.clients if runs]
        answers = defaultdict(list)
        for (db, ids), (rows, errors) in zip(jobs, self.workers.map(read_source, jobs, bulk=bulk)):
            problems = defaultdict(list)
            for error in errors:
                problems[error["run"]].append(error)
            for run in ids:
                issues = problems.get(run, [])
                if not pinned and issues and "metric" not in issues[0] and issues[0]["code"] == "run_not_found":
                    continue
                answers[run].append((db._source, rows, issues))

        results, failures = _Results(), []
        for run in runs:
            replies = answers[run]
            if not replies:
                failures.append(dict(source=", ".join(db._source for db in self.clients),
                                     run=run, code="run_not_found", message=f"No such run: {run!r}"))
            elif len(replies) > 1:
                # A missing column or failed table still identifies an owner.
                blocked = [e for _, _, issues in replies for e in issues
                           if "metric" not in e and e["code"] != "table_read_failed"]
                if blocked:
                    failures.extend(blocked[:1] if blocked[0]["code"] == "invalid_run_id" else blocked)
                else:
                    sources = ", ".join(source for source, _, _ in replies)
                    failures.append(dict(source=sources, run=run, code="ambiguous_run",
                                         message=f"Multiple owners of {run!r}: {sources}"))
            else:
                _, rows, issues = replies[0]
                failures.extend(issues)
                if run in rows:
                    results[run] = rows[run]
                    if run in rows.hot_tail:
                        results.hot_tail[run] = rows.hot_tail[run]
        return results, failures
