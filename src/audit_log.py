"""Append-only hash-chained audit log.

Each JSONL record stores ``prev_hash`` and ``entry_hash``. The hash covers the
canonical JSON of the record without ``entry_hash``, so a later edit of any
earlier line breaks ``verify_audit_chain``. This is a local integrity check
in the spirit of a write-once ledger, not a distributed blockchain.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

GENESIS = "GENESIS"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return str(value)


def _canonical(body: dict[str, Any]) -> bytes:
    return json.dumps(
        _jsonable(body),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(body)).hexdigest()


class HashChainedAuditLog:
    """Append-only JSONL trail. Existing files are continued, never rewritten."""

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        if not self.filepath.exists() or self.filepath.stat().st_size == 0:
            return GENESIS
        last = ""
        with self.filepath.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if not last:
            return GENESIS
        return str(json.loads(last)["entry_hash"])

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = {
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "payload": _jsonable(payload),
            "prev_hash": self._last_hash,
        }
        record = dict(body)
        record["entry_hash"] = _digest(body)
        with self.filepath.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._last_hash = record["entry_hash"]
        return record

    @staticmethod
    def verify_chain(filepath: str | Path) -> tuple[bool, int]:
        return verify_audit_chain(filepath)


def verify_audit_chain(filepath: str | Path) -> tuple[bool, int]:
    """Return ``(True, count)`` when every link and digest matches.

    A missing file is an empty valid chain. The count is the index of the
    first bad record when the chain fails.
    """

    path = Path(filepath)
    if not path.exists():
        return True, 0
    previous = GENESIS
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("prev_hash") != previous:
                return False, count
            stored = record.get("entry_hash")
            body = {key: value for key, value in record.items() if key != "entry_hash"}
            if stored != _digest(body):
                return False, count
            previous = str(stored)
            count += 1
    return True, count
