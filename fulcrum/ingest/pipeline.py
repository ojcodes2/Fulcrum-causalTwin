"""Heterogeneous ingestion.

Real plants do not hand you a tidy matrix. They hand you:

* dense sensor frames at several cadences, with dropouts;
* an append-only event log with irregular timestamps;
* categorical mode strings.

This module folds all of that onto one clock and produces a `Panel`. Event
channels become both an impulse indicator and an exponential-decay "recency"
feature, because a deploy that happened four minutes ago is still causally
live even though the impulse is zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fulcrum.core.types import Panel, VarKind, Variable


@dataclass
class IngestConfig:
    freq_seconds: float = 30.0
    # Forward-fill horizon for slow or dropped channels, in samples.
    max_ffill: int = 12
    # Half-life, in samples, of the event-recency decay feature.
    event_half_life: float = 8.0
    add_event_decay: bool = True
    # Rolling window used for drift/stationarity reporting.
    drift_window: int = 300


class Ingestor:
    """Folds multi-rate sensors, event logs and categorical modes into one panel."""

    def __init__(self, variables: dict[str, Variable], config: IngestConfig | None = None):
        self.variables = dict(variables)
        self.cfg = config or IngestConfig()
        self.report_: dict = {}

    # ------------------------------------------------------------------

    def _grid(self, frames: list[pd.DataFrame]) -> pd.DatetimeIndex:
        starts = [f.index.min() for f in frames if len(f)]
        ends = [f.index.max() for f in frames if len(f)]
        if not starts:
            raise ValueError("no data supplied to ingestor")
        return pd.date_range(
            min(starts), max(ends),
            freq=pd.Timedelta(seconds=self.cfg.freq_seconds),
        )

    def _align_sensor(self, frame: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
        """Resample onto the grid. Values are averaged within a bucket, then
        gaps are bridged with a bounded forward fill so a slow channel does
        not silently become a step function forever."""
        out = frame.reindex(frame.index.union(grid)).sort_index()
        out = out.interpolate(method="time", limit=self.cfg.max_ffill, limit_area="inside")
        out = out.reindex(grid)
        out = out.ffill(limit=self.cfg.max_ffill).bfill(limit=self.cfg.max_ffill)
        return out

    def _encode_events(self, events: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}
        if events is None or not len(events):
            return pd.DataFrame(index=grid)

        ev = events.copy()
        ev["timestamp"] = pd.to_datetime(ev["timestamp"])
        step = pd.Timedelta(seconds=self.cfg.freq_seconds)

        for etype, grp in ev.groupby("event_type"):
            impulse = np.zeros(len(grid))
            idx = np.searchsorted(grid.values, grp["timestamp"].values)
            idx = idx[(idx >= 0) & (idx < len(grid))]
            mags = grp["magnitude"].to_numpy(dtype=float) if "magnitude" in grp else None
            for j, i in enumerate(idx):
                impulse[i] = max(impulse[i], float(mags[j]) if mags is not None else 1.0)
            cols[str(etype)] = impulse

            if self.cfg.add_event_decay:
                lam = np.log(2.0) / max(self.cfg.event_half_life, 1e-6)
                decay = np.zeros(len(grid))
                acc = 0.0
                for i in range(len(grid)):
                    acc = acc * np.exp(-lam) + impulse[i]
                    decay[i] = acc
                cols[f"{etype}__recency"] = decay

        return pd.DataFrame(cols, index=grid)

    def _encode_modes(self, modes: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
        if modes is None or not len(modes):
            return pd.DataFrame(index=grid)
        out = {}
        aligned = modes.reindex(modes.index.union(grid)).sort_index().ffill().reindex(grid)
        for col in aligned.columns:
            cats = pd.Categorical(aligned[col])
            # Ordinal encoding keeps the panel numeric and preserves the
            # natural ordering of severity-style modes.
            out[col] = cats.codes.astype(float)
            self.variables.setdefault(
                col,
                Variable(name=col, kind=VarKind.STATE, description=f"mode {col}",
                         categories=tuple(map(str, cats.categories))),
            )
        return pd.DataFrame(out, index=grid)

    # ------------------------------------------------------------------

    def run(self, streams: dict) -> Panel:
        sensor_frames = list(streams.get("sensors", {}).values())
        grid = self._grid(sensor_frames)

        parts = [self._align_sensor(f, grid) for f in sensor_frames]
        merged = pd.concat(parts, axis=1)
        merged = merged.loc[:, ~merged.columns.duplicated()]

        ev = self._encode_events(streams.get("events"), grid)
        md = self._encode_modes(streams.get("modes"), grid)

        frame = pd.concat([merged, ev, md], axis=1)
        frame = frame.loc[:, ~frame.columns.duplicated()]

        # Any residual gaps (leading edges, long outages) get median filled so
        # downstream estimators never see NaN, and we record how much we faked.
        missing_before = frame.isna().mean().to_dict()
        frame = frame.ffill().bfill()
        frame = frame.fillna(frame.median(numeric_only=True)).fillna(0.0)

        derived = {c: c.split("__")[0] for c in frame.columns if "__recency" in c}

        panel = Panel(
            frame=frame.astype(float),
            variables={k: v for k, v in self.variables.items() if k in frame.columns}
            | {k: v for k, v in self.variables.items() if k not in frame.columns},
            derived_from=derived,
            sample_seconds=self.cfg.freq_seconds,
        )

        self.report_ = {
            "n_samples": int(len(frame)),
            "n_channels": int(frame.shape[1]),
            "grid_seconds": self.cfg.freq_seconds,
            "imputed_fraction": {k: round(float(v), 4)
                                 for k, v in missing_before.items() if v > 0},
            "event_channels": [c for c in ev.columns],
            "mode_channels": [c for c in md.columns],
            "constant_channels": [c for c in frame.columns if frame[c].std() < 1e-12],
        }
        return panel

    # ------------------------------------------------------------------

    def drift(self, panel: Panel) -> pd.DataFrame:
        """Compare the most recent window against the historical baseline.

        A causal graph fitted on stale data is worse than no graph, so the
        twin uses this to decide when to re-discover structure.
        """
        w = self.cfg.drift_window
        f = panel.frame
        if len(f) < 2 * w:
            w = max(len(f) // 3, 10)
        recent, base = f.iloc[-w:], f.iloc[:-w]
        rows = []
        for c in f.columns:
            b, r = base[c].to_numpy(), recent[c].to_numpy()
            sb = b.std() + 1e-12
            shift = (r.mean() - b.mean()) / sb
            var_ratio = (r.std() + 1e-12) / sb
            rows.append({
                "channel": c,
                "mean_shift_sigma": float(shift),
                "variance_ratio": float(var_ratio),
                "drifting": bool(abs(shift) > 1.0 or var_ratio > 2.0 or var_ratio < 0.5),
            })
        return pd.DataFrame(rows).sort_values(
            "mean_shift_sigma", key=np.abs, ascending=False
        ).reset_index(drop=True)


def add_lags(panel: Panel, columns: list[str], lags: list[int]) -> Panel:
    """Append lagged copies of selected channels, for temporal discovery."""
    f = panel.frame.copy()
    derived = dict(panel.derived_from)
    for c in columns:
        if c not in f.columns:
            continue
        for L in lags:
            if L <= 0:
                continue
            name = f"{c}__lag{L}"
            f[name] = panel.frame[c].shift(L)
            derived[name] = c
    f = f.bfill()
    return Panel(frame=f, variables=panel.variables, derived_from=derived,
                 sample_seconds=panel.sample_seconds)
