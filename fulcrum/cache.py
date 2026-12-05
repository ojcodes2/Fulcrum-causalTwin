"""Persistence for fitted twins.

Building a twin costs 60-140 seconds of structure learning and model
fitting. That is fine on a workstation and unacceptable as a cold start on
a deployed service, where the first visitor would sit watching a progress
bar. A fitted twin compresses to a few megabytes and reloads in well under
a second, so the work is done once at image build time and the container
simply reads the result.

The cache is keyed by scenario *and* by the data parameters that produced
it, so a twin built from different history is never silently reused.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib

log = logging.getLogger("fulcrum.cache")

CACHE_ENV = "FULCRUM_CACHE_DIR"
DEFAULT_DIR = ".cache"
FORMAT_VERSION = 1


def cache_dir() -> Path:
    d = Path(os.environ.get(CACHE_ENV, DEFAULT_DIR))
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(key: str, n: int, seed: int) -> Path:
    return cache_dir() / f"{key}-n{n}-s{seed}-v{FORMAT_VERSION}.joblib"


def save(twin, key: str, n: int, seed: int) -> Path:
    path = cache_path(key, n, seed)
    tmp = path.with_suffix(".tmp")
    joblib.dump(twin, tmp, compress=3)
    tmp.replace(path)  # atomic: never leave a half-written cache behind
    log.info("cached %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    return path


def load(key: str, n: int, seed: int):
    """Return the cached twin, or None if there isn't a usable one."""
    path = cache_path(key, n, seed)
    if not path.exists():
        return None
    try:
        twin = joblib.load(path)
    except Exception as exc:  # a stale or corrupt cache must not be fatal
        log.warning("ignoring unreadable cache %s: %s", path.name, exc)
        return None
    # A cache written by different code can load but be subtly wrong.
    if getattr(twin, "graph", None) is None or getattr(twin, "scm", None) is None:
        log.warning("ignoring incomplete cache %s", path.name)
        return None
    return twin


def available() -> list[str]:
    return sorted(p.name for p in cache_dir().glob(f"*-v{FORMAT_VERSION}.joblib"))
