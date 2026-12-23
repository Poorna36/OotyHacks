"""JSONL logger with secret redaction."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class JsonlLogger:
    """Thread-safe JSONL event logger that redacts secrets before writing."""

    def __init__(self, log_path: Path, secrets: tuple[str, ...] = ()) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._secrets = tuple(s for s in secrets if s)
        self._lock = threading.Lock()

    def _redact(self, obj: Any) -> Any:
        if isinstance(obj, str):
            out = obj
            for s in self._secrets:
                if s in out:
                    out = out.replace(s, "***")
            return out
        if isinstance(obj, dict):
            return {k: self._redact(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._redact(v) for v in obj]
        return obj

    def log(
        self,
        step: str,
        event: str,
        level: str = "INFO",
        **fields: Any,
    ) -> None:
        record: dict[str, Any] = {
            "ts": utc_now_iso(),
            "step": step,
            "level": level,
            "event": event,
        }
        for k, v in fields.items():
            if v is not None:
                record[k] = self._redact(v)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def info(self, step: str, event: str, **fields: Any) -> None:
        self.log(step, event, level="INFO", **fields)

    def warn(self, step: str, event: str, **fields: Any) -> None:
        self.log(step, event, level="WARN", **fields)

    def error(self, step: str, event: str, **fields: Any) -> None:
        self.log(step, event, level="ERROR", **fields)


class RetryQueue:
    """Append-only retry list per step (JSONL)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(self, item_id: str, url: str, error: str, extra: dict[str, Any] | None = None) -> None:
        rec: dict[str, Any] = {
            "ts": utc_now_iso(),
            "item_id": item_id,
            "url": url,
            "error": error,
        }
        if extra:
            rec["extra"] = extra
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def failed_ids(self) -> set[str]:
        if not self.path.exists():
            return set()
        ids: set[str] = set()
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "item_id" in rec:
                        ids.add(str(rec["item_id"]))
                except json.JSONDecodeError:
                    continue
        return ids

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
