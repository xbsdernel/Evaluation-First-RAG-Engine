"""Disk cache for gateway responses (ISS-004).

Keys are derived by the gateway from ``(model, prompt_hash, parameters)``;
this class only persists JSON payloads under those keys, one file per entry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DiskCache:
    """Append-only-on-write JSON file cache rooted at a directory."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, payload: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
