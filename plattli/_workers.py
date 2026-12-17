"""Bound work across concurrent requests to a single dataset."""

import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from itertools import islice
from queue import SimpleQueue


class _Workers:
    def __init__(self, workers):
        if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self._size = workers
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="plattli")
        self._slots = threading.BoundedSemaphore(workers)
        self._bulk = threading.Lock()

    def close(self):
        self._pool.shutdown()

    def run(self, fn, *args):
        with self._slots:
            return fn(*args)

    def _submit(self, fn, item):
        # ThreadPoolExecutor alone bounds running tasks but has an unbounded queue.
        self._slots.acquire()
        try:
            future = self._pool.submit(fn, item)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def map(self, fn, items, *, bulk=False):
        """Yield in order. Leave room for a poll during a scan or column batch."""
        limit = max(1, self._size - 1) if bulk else self._size
        with self._bulk if bulk else nullcontext():
            if self._size == 1 or len(items) == 1:
                for item in items:
                    yield self.run(fn, item)
                return
            todo = enumerate(items)
            pending = {}
            order = SimpleQueue()
            if not bulk:
                results = [None] * len(items)
            try:
                for _ in range(len(items)):
                    for i, item in islice(todo, limit - len(pending)):
                        future = self._submit(fn, item)
                        pending[future] = i
                        if bulk:
                            # Consume in submission order to bound retained arrays.
                            order.put(future)
                        else:
                            # Refill a short poll as soon as any read finishes.
                            future.add_done_callback(order.put)
                    future = order.get()
                    index = pending.pop(future)
                    if bulk:
                        yield future.result()
                    else:
                        results[index] = future.result()
                if not bulk:
                    yield from results
            finally:
                # A failed scan or an abandoned iterator must release its slots
                # before the next bulk request starts submitting work.
                if pending:
                    for future in pending:
                        future.cancel()
                    wait(pending)
