"""The judge's on-disk verdict cache: a JSON object (the format eval/ reads), shared safely by
several processes on one file."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .store import atomic_write, lock_file

log = logging.getLogger("mcpguard.judge")


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def read_cache_file(path: Path) -> dict[str, dict]:
    """Entries of a cache file; a missing, unreadable or malformed file is an empty cache (logged)."""
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        log.warning("judge cache %s unreadable, ignoring it: %s", path, _err(e))
        return {}
    if not isinstance(data, dict):
        log.warning("judge cache %s is not a JSON object, ignoring it", path)
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}


class CacheFile:
    """An exclusive lock on a sidecar `.lock` file (store.lock_file) serialises read-merge-write;
    the new content is written with store.atomic_write. The file is re-read only when another
    process replaced it since our last write; the oldest entries beyond `max_entries` are
    dropped. Errors are logged, never raised. `merge` blocks on file I/O: call it in a thread."""

    def __init__(self, path: Path, max_entries: int):
        self.path, self.max_entries = path, max_entries
        self._mirror: dict[str, dict] | None = None   # file content as of our last write
        self._sig: tuple | None = None

    def _stat(self) -> tuple | None:
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return st.st_ino, st.st_mtime_ns, st.st_size

    def merge(self, entries: dict[str, dict]) -> None:
        try:
            with lock_file(self.path.with_name(self.path.name + ".lock")):
                unchanged = self._mirror is not None and self._stat() == self._sig
                disk = self._mirror if unchanged else read_cache_file(self.path)
                self._mirror = None   # until this write succeeds
                for k, v in entries.items():
                    disk.pop(k, None)
                    disk[k] = v
                for k in list(disk)[:max(len(disk) - self.max_entries, 0)]:
                    del disk[k]
                # one C-encoder pass: 5x faster than json.dump's many small writes
                atomic_write(self.path, json.dumps(disk).encode())
                self._mirror, self._sig = disk, self._stat()
        except (OSError, TypeError, ValueError) as e:
            log.warning("judge cache %s not saved: %s", self.path, _err(e))
