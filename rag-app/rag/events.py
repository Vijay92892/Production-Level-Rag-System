"""App events: one JSON log line each, and optionally saved to the database for the Health page.

Events hold event names, model names, timings and error types only. Questions, answers and
document text must never be saved, because visitors may type or upload private things. So only
the detail fields in ALLOWED_FIELDS are kept, and text values are cut short.
"""

import json
import logging
import queue
import threading
from datetime import datetime, timezone

log = logging.getLogger("rag_app")

# Every detail field any event may carry. Add a field here only if it can never hold
# visitor text: counts, timings, flags, model names, error class names.
ALLOWED_FIELDS = frozenset({
    "answer_model", "chunks", "cited", "claims", "error", "first_seconds", "keyword_only",
    "opinions", "partway", "reason", "refused", "restarts", "role", "supported", "whole_document",
})
MAX_TEXT = 80  # long enough for a model or error name, too short for a pasted paragraph
QUEUE_SIZE = 500
IDLE_SECONDS = 60  # the writer thread stops after this long without events, and restarts on demand


def _clean(value):
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    return str(value)[:MAX_TEXT]


class EventLog:
    """Call it like log("question_answered", model=..., seconds=..., cited=2).

    `model` and `seconds` get their own columns; the allowed detail fields are stored as JSON.
    With a store, events go into a bounded queue that one background thread writes to the
    database, so a slow or broken database never delays an answer, and a burst of events can't
    start more threads than one. If the queue is full, events are dropped and counted."""

    def __init__(self, store=None, queue_size: int = QUEUE_SIZE):
        self.store = store
        self.dropped = 0
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._writer: threading.Thread | None = None

    def __call__(self, event: str, model: str | None = None, seconds: float | None = None, **detail) -> None:
        unknown = sorted(set(detail) - ALLOWED_FIELDS)
        if unknown:
            log.warning(json.dumps({"event": "event_fields_dropped", "for": event, "fields": unknown}))
        detail = {k: _clean(v) for k, v in detail.items() if k in ALLOWED_FIELDS}
        model = _clean(model)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        extra = {k: v for k, v in (("model", model), ("seconds", seconds)) if v is not None}
        log.info(json.dumps({"time": now, "event": event, **extra, **detail}))
        if self.store is None:
            return
        try:
            self._queue.put_nowait((event, model, seconds, detail))
        except queue.Full:
            self.dropped += 1
            return
        self._start_writer()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every queued event is saved (or given up on). True if it finished in time."""
        import time

        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True

    def _start_writer(self) -> None:
        with self._lock:
            if self._writer is None or not self._writer.is_alive():
                self._writer = threading.Thread(target=self._write, name="event-writer", daemon=True)
                self._writer.start()

    def _write(self) -> None:
        while True:
            try:
                event, model, seconds, detail = self._queue.get(timeout=IDLE_SECONDS)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():  # an event may have arrived just now
                        self._writer = None
                        return
                continue
            try:
                self.store.record_event(event, model, seconds, detail)
            except Exception as error:
                log.warning(json.dumps({"event": "event_not_saved", "error": type(error).__name__}))
            finally:
                self._queue.task_done()
