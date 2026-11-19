"""Process-wide NCBI pacing and optional per-run request diagnostics."""
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import threading

ncbi_lock = threading.Lock()
ncbi_last = 0.0
event_path = ContextVar("retrieval_event_path", default=None)


def record(**fields):
    path = event_path.get()
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), **fields},
                                    ensure_ascii=False) + "\n")
