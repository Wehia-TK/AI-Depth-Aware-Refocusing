"""In-memory LRU and on-disk `.npy` caching for monocular depth maps."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

from refocus.types import FloatImage, FloatMap


class DepthCache:
    """Two-tier (in-memory LRU + optional disk `.npy`) cache for float32 depth maps.

    Keys are SHA-256 digests derived either from:
    - image bytes + shape + `model_name` when `cache_key` is ``None``, or
    - explicit `cache_key` + `model_name` when `cache_key` is provided.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        max_memory_items: int = 16,
    ) -> None:
        if max_memory_items < 0:
            raise ValueError(f"max_memory_items must be >= 0, got {max_memory_items}")
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.max_memory_items: int = int(max_memory_items)
        self._memory: OrderedDict[str, FloatMap] = OrderedDict()

    @staticmethod
    def make_key(
        image_rgb: FloatImage,
        model_name: str,
        *,
        cache_key: str | None = None,
    ) -> str:
        """Compute a deterministic, filesystem-safe SHA-256 cache key."""
        hasher = hashlib.sha256()
        hasher.update(model_name.encode("utf-8"))
        hasher.update(b"\x00")
        if cache_key is not None:
            hasher.update(b"explicit\x00")
            hasher.update(cache_key.encode("utf-8"))
        else:
            arr = np.ascontiguousarray(image_rgb, dtype=np.float32)
            hasher.update(b"content\x00")
            hasher.update(f"{arr.shape}:{arr.dtype}".encode("ascii"))
            hasher.update(b"\x00")
            hasher.update(arr.tobytes())
        return hasher.hexdigest()

    def disk_path(self, key: str) -> Path | None:
        """Return the `.npy` path for `key`, or ``None`` if disk caching is disabled."""
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{key}.npy"

    def get(self, key: str) -> FloatMap | None:
        """Retrieve a cached float32 depth map by key, promoting hits in the LRU."""
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key].copy()

        path = self.disk_path(key)
        if path is not None and path.is_file():
            try:
                loaded = np.load(path, allow_pickle=False)
            except (OSError, ValueError):
                return None
            if loaded.ndim != 2:
                return None
            arr = np.ascontiguousarray(loaded, dtype=np.float32)
            self._store_in_memory(key, arr)
            return arr.copy()

        return None

    def put(self, key: str, depth_map: FloatMap) -> None:
        """Store a float32 depth map in memory LRU and (if configured) on disk."""
        arr = np.ascontiguousarray(depth_map, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {arr.shape}")

        self._store_in_memory(key, arr)

        path = self.disk_path(key)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{key}_", suffix=".tmp", dir=str(path.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    np.save(handle, arr, allow_pickle=False)
                os.replace(tmp_path, path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise

    def clear(self, *, include_disk: bool = False) -> None:
        """Clear in-memory LRU entries and optionally delete `.npy` files on disk."""
        self._memory.clear()
        if include_disk and self.cache_dir is not None and self.cache_dir.is_dir():
            for npy_file in self.cache_dir.glob("*.npy"):
                npy_file.unlink(missing_ok=True)

    def _store_in_memory(self, key: str, arr: FloatMap) -> None:
        if self.max_memory_items == 0:
            return
        if key in self._memory:
            self._memory.move_to_end(key)
        self._memory[key] = arr.copy()
        while len(self._memory) > self.max_memory_items:
            self._memory.popitem(last=False)

    def __len__(self) -> int:
        return len(self._memory)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self._memory:
            return True
        path = self.disk_path(key)
        return path is not None and path.is_file()
