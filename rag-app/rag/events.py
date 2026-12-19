"""App events: one JSON log line each, and optionally saved to the database for the Health page.

Events hold event names, model names, timings and error types only. Never put questions,
answers or document text in them: visitors may type or upload private things.
"""

import json
import logging
import threading
from datetime import datetime, timezone

log = logging.getLogger("rag_app")


class EventLog:
    """Call it like log("question_answered", model=..., seconds=..., cited=2).

    `model` and `seconds` get their own columns; everything else is stored as detail. With a
    store, events are saved in a background thread, so a slow or broken database never delays
    or breaks an answer."""

    def __init__(self, store=None):
        self.store = store

    def __call__(self, event: str, model: str | None = None, seconds: float | None = None, **detail) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        extra = {k: v for k, v in (("model", model), ("seconds", seconds)) if v is not None}
        log.info(json.dumps({"time": now, "event": event, **extra, **detail}))
        if self.store is not None:
            threading.Thread(target=self._save, args=(event, model, seconds, detail), daemon=True).start()

    def _save(self, event, model, seconds, detail) -> None:
        try:
            self.store.record_event(event, model, seconds, detail)
        except Exception as error:
            log.warning(json.dumps({"event": "event_not_saved", "error": type(error).__name__}))
