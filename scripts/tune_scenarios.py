"""Diagnostic for scenario calibration.

Checks that each twin is healthy when clean, genuinely fails under its
injected faults, and never pins against its clips.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fulcrum.scenarios import registry

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)


def report(key: str, n: int = 3000, seeds: tuple[int, ...] = (1, 2, 3)) -> None:
    s = registry.get(key)
    clean_rates, fault_rates = [], []
    for seed in seeds:
        c = s.simulate(n=n, seed=seed, faults=[])
        f = s.simulate(n=n, seed=seed)
        clean_rates.append(s.failure_rate(c) * 100)
        fault_rates.append(s.failure_rate(f) * 100)

    c = s.simulate(n=n, seed=seeds[0], faults=[])
    f = s.simulate(n=n, seed=seeds[0])
    late = f.iloc[int(n * 0.72):]

    print(f"\n{'=' * 78}\n{key.upper()}  ({s.title})  KPI={s.kpi} {s.failure_direction} {s.failure_threshold}")
    print(f"  clean failure %: {np.mean(clean_rates):6.2f}  (per-seed {[round(x,1) for x in clean_rates]})")
    print(f"  fault failure %: {np.mean(fault_rates):6.2f}  (per-seed {[round(x,1) for x in fault_rates]})")
    print(f"  late-window failure %: {s.failure_rate(late) * 100:6.2f}")

    pinned = []
    for name, spec in s.nodes.items():
        if not spec.clip:
            continue
        lo, hi = spec.clip
        v = f[name].to_numpy()
        frac = float(((v <= lo + 1e-9) | (v >= hi - 1e-9)).mean())
        if frac > 0.02:
            pinned.append((name, round(frac * 100, 1)))
    print(f"  clipped >2% of the time: {pinned if pinned else 'none'}")

    flat = [c_ for c_ in f.columns if f[c_].std() < 1e-8]
    print(f"  degenerate columns: {flat if flat else 'none'}")

    drivers = [p for p in s.nodes[s.kpi].parents]
    q = [0.5, 0.9, 0.99, 1.0]
    comp = pd.concat(
        [c[drivers + [s.kpi]].quantile(q).add_suffix("|clean"),
         late[drivers + [s.kpi]].quantile(q).add_suffix("|fault")],
        axis=1,
    ).round(2)
    print(comp.T)


if __name__ == "__main__":
    keys = sys.argv[1:] or registry.available()
    for k in keys:
        report(k)
