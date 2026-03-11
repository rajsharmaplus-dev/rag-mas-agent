"""
Observability Tracer
Logs structured JSON traces for every agent call to traces.jsonl
"""

import json
import os
import uuid
from datetime import datetime, timezone

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
LOG_FILE = os.path.join(LOG_DIR, "traces.jsonl")


def log_trace(data: dict):
    """Append a structured trace log entry."""
    os.makedirs(LOG_DIR, exist_ok=True)
    entry = {
        "trace_id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **data,
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def read_traces(limit: int = 50) -> list:
    """Read recent trace entries from the log file."""
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, "r") as f:
        lines = f.readlines()
    entries = []
    for line in reversed(lines[-limit:]):
        try:
            entries.append(json.loads(line.strip()))
        except Exception:
            continue
    return entries


def clear_traces():
    """Clear all trace logs."""
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
