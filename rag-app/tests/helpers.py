"""Shared test helpers."""

import threading


def finish_background_work(pipeline, timeout: float = 10.0) -> None:
    """Let answer checks and event writes from a test finish before the next test starts.

    Otherwise a check that ends after its test writes an event into the shared test database,
    and a later test that counts events sees it."""
    for thread in threading.enumerate():
        if thread.name == "answer-check":
            thread.join(timeout)
    flush = getattr(pipeline.events, "flush", None)
    if flush is not None:
        flush(timeout)
