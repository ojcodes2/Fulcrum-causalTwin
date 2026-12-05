"""Build every twin and write it to the cache.

Run at image build time so the container starts serving immediately
instead of spending two minutes per scenario on structure learning.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings

from fulcrum import cache
from fulcrum.engine import CausalTwin, EngineConfig
from fulcrum.scenarios import registry

warnings.filterwarnings("ignore")


def build(key: str, n: int, seed: int, force: bool) -> bool:
    if not force and cache.load(key, n, seed) is not None:
        print(f"  {key:<14} already cached, skipping")
        return True
    t0 = time.time()
    try:
        twin = CausalTwin.from_scenario(key, n=n, seed=seed, config=EngineConfig())
        twin.fit()
        twin.effects()    # warm the caches the dashboard reads on first paint
        twin.diagnose()
        path = cache.save(twin, key, n, seed)
    except Exception as exc:
        print(f"  {key:<14} FAILED after {time.time() - t0:.0f}s: "
              f"{type(exc).__name__}: {exc}")
        return False
    size = path.stat().st_size / 1e6
    print(f"  {key:<14} built in {time.time() - t0:5.0f}s  ->  "
          f"{path.name}  ({size:.1f} MB)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="*", default=None)
    ap.add_argument("-n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    keys = args.scenarios or registry.available()
    print(f"Pre-building {len(keys)} twin(s) into {cache.cache_dir()}")
    t0 = time.time()
    ok = all([build(k, args.n, args.seed, args.force) for k in keys])
    print(f"Done in {time.time() - t0:.0f}s. Cache: {cache.available()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
