"""Fitted structural causal model: the executable half of the twin.

The graph says *what* influences what. This module learns *how much*, then
runs the system forward under hypothetical conditions.

Three operations matter, and they are genuinely different:

* **Observation** - replay history. What did happen.
* **Intervention** - `do(X := v)` cuts X loose from its own causes and
  forces a value, then propagates. What would happen if we acted.
* **Counterfactual** - infer the specific noise terms that produced *this*
  episode, then rerun that same episode with one thing changed. What would
  have happened, to us, last Tuesday.

Root nodes are replayed from real history rather than resampled, so a
simulated day keeps its diurnal shape and its correlations between
exogenous drivers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from fulcrum.core.types import Intervention, Panel, Variable


@dataclass
class SCMConfig:
    kpi: str = ""
    failure_threshold: float = 1.0
    failure_direction: str = "above"
    # Fraction of rows held out to choose between linear and nonlinear fits.
    holdout: float = 0.25
    # A nonlinear fit must beat the linear one by this much R2 to be used.
    nonlinear_margin: float = 0.015
    max_lag: int = 2
    random_state: int = 0
    # Interventions are clipped to this quantile range of observed support.
    support_quantile: float = 0.02


def _is_integrator(x: np.ndarray, rho_min: float = 0.995,
                   ratio_max: float = 0.05, window_frac: float = 0.4) -> bool:
    """True when a channel accumulates rather than responds.

    Judged on an early window, for the same reason as the discovery-side
    test: a developing fault produces a long one-way ramp that mimics
    accumulation. Differencing a leaking channel would model its increments
    and hide exactly the drift we need the residual to expose.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 20 or np.std(x) < 1e-12:
        return False
    cut = max(int(len(x) * window_frac), 200)
    if len(x) > cut:
        x = x[:cut]
    if np.std(x) < 1e-12:
        return False
    x0, x1 = x[:-1], x[1:]
    denom = np.std(x0) * np.std(x1)
    if denom <= 0:
        return False
    rho = float(np.mean((x0 - x0.mean()) * (x1 - x1.mean())) / denom)
    ratio = float(np.var(np.diff(x)) / (np.var(x) + 1e-12))
    return bool(rho > rho_min and ratio < ratio_max)


@dataclass
class NodeModel:
    name: str
    parents: list[tuple[str, int]]
    kind: str  # root | linear | nonlinear
    estimator: object | None = None
    residuals: np.ndarray = field(default_factory=lambda: np.zeros(1))
    r2: float = 0.0
    support: tuple[float, float] = (-np.inf, np.inf)
    observed: np.ndarray = field(default_factory=lambda: np.zeros(1))
    clip: tuple[float, float] | None = None
    # Parents-only twin of the above, excluding the node's own history.
    # Used solely for fault localisation; see fit() for why.
    structural_estimator: object | None = None
    structural_parents: list[tuple[str, int]] = field(default_factory=list)
    structural_r2: float = 0.0
    structural_differenced: bool = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            return np.zeros(len(X))
        return np.asarray(self.estimator.predict(X), dtype=float)


class StructuralCausalModel:
    def __init__(self, config: SCMConfig | None = None,
                 variables: dict[str, Variable] | None = None):
        self.cfg = config or SCMConfig()
        self.variables = variables or {}
        self.models: dict[str, NodeModel] = {}
        self.order: list[str] = []
        self.graph: nx.DiGraph | None = None
        self.columns: list[str] = []
        self.history_: pd.DataFrame | None = None
        self.report_: dict = {}

    # ------------------------------------------------------------- fit

    def _design(self, frame: pd.DataFrame, parents: list[tuple[str, int]]) -> np.ndarray:
        cols = []
        for p, lag in parents:
            s = frame[p]
            cols.append((s.shift(lag) if lag > 0 else s).to_numpy(dtype=float))
        return np.column_stack(cols) if cols else np.zeros((len(frame), 0))

    def fit(self, panel: Panel, graph: nx.DiGraph) -> "StructuralCausalModel":
        frame = panel.frame
        self.graph = graph
        self.history_ = frame
        self.columns = [c for c in graph.nodes if c in frame.columns]

        # Contemporaneous subgraph defines evaluation order.
        contemp = nx.DiGraph()
        contemp.add_nodes_from(self.columns)
        for u, v, d in graph.edges(data=True):
            if u in self.columns and v in self.columns and d.get("lag", 0) == 0:
                contemp.add_edge(u, v)
        self.order = list(nx.topological_sort(contemp))

        rng = np.random.default_rng(self.cfg.random_state)
        n = len(frame)
        cut = int(n * (1 - self.cfg.holdout))
        qlo, qhi = self.cfg.support_quantile, 1 - self.cfg.support_quantile
        fits = {}

        for name in self.order:
            y = frame[name].to_numpy(dtype=float)
            parents = [(u, graph.edges[u, name].get("lag", 0))
                       for u in graph.predecessors(name) if u in frame.columns]
            # Give every endogenous node its own recent history: most
            # physical channels have inertia, and without an autoregressive
            # term the simulator produces jittery, memoryless trajectories.
            if parents:
                parents = parents + [(name, 1)]

            support = (float(np.quantile(y, qlo)), float(np.quantile(y, qhi)))
            var = self.variables.get(name)
            clip = var.bounds if var and var.bounds else None

            if not parents:
                self.models[name] = NodeModel(name, [], "root", None,
                                              np.zeros(1), 0.0, support, y, clip)
                continue

            X = self._design(frame, parents)
            ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
            Xo, yo = X[ok], y[ok]
            if len(yo) < 50:
                self.models[name] = NodeModel(name, [], "root", None,
                                              np.zeros(1), 0.0, support, y, clip)
                continue

            tr = slice(0, min(cut, len(yo)))
            te = slice(min(cut, len(yo)), len(yo))
            Xtr, ytr, Xte, yte = Xo[tr], yo[tr], Xo[te], yo[te]
            if len(yte) < 20:
                Xtr, ytr, Xte, yte = Xo, yo, Xo, yo

            lin = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xtr, ytr)
            lin_r2 = float(lin.score(Xte, yte))

            nl = HistGradientBoostingRegressor(
                max_iter=220, learning_rate=0.08, max_depth=None,
                min_samples_leaf=25, l2_regularization=1.0,
                random_state=self.cfg.random_state,
            ).fit(Xtr, ytr)
            nl_r2 = float(nl.score(Xte, yte))

            if nl_r2 > lin_r2 + self.cfg.nonlinear_margin:
                est, kind, r2 = nl, "nonlinear", nl_r2
            else:
                est, kind, r2 = lin, "linear", lin_r2

            est.fit(Xo, yo)  # refit on everything once chosen
            resid = yo - est.predict(Xo)

            # A second model on the parents ALONE. The simulation model above
            # includes the node's own previous value, which is what keeps
            # rollouts smooth -- but it also means a slowly ramping fault is
            # almost perfectly predicted by "whatever it was a moment ago",
            # so the fault hides in plain sight and the residual stays flat.
            # Stripping the autoregressive term restores the question we
            # actually want answered for diagnosis: is this channel
            # consistent with its *inputs*?
            struct_parents = [(p, lag) for (p, lag) in parents if p != name]
            struct_est, struct_r2 = None, 0.0
            # Accumulators (cycle count, state of charge, tool wear) hold a
            # level that no instantaneous parent can explain, so a
            # level-based residual would brand every integrator as faulty.
            # For those we model the increment instead, which is what the
            # parents actually drive.
            integrator = _is_integrator(y)
            if struct_parents:
                Xs = self._design(frame, struct_parents)
                ys_target = np.concatenate([[0.0], np.diff(y)]) if integrator else y
                oks = ~np.isnan(Xs).any(axis=1) & ~np.isnan(ys_target)
                Xs, ys = Xs[oks], ys_target[oks]
                if len(ys) >= 50:
                    s_lin = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(
                        Xs[:cut], ys[:cut])
                    s_nl = HistGradientBoostingRegressor(
                        max_iter=150, learning_rate=0.08, min_samples_leaf=25,
                        l2_regularization=1.0,
                        random_state=self.cfg.random_state).fit(Xs[:cut], ys[:cut])
                    s_lin_r2 = float(s_lin.score(Xs[cut:], ys[cut:])) \
                        if len(ys) - cut > 20 else float(s_lin.score(Xs, ys))
                    s_nl_r2 = float(s_nl.score(Xs[cut:], ys[cut:])) \
                        if len(ys) - cut > 20 else float(s_nl.score(Xs, ys))
                    struct_est = s_nl if s_nl_r2 > s_lin_r2 + self.cfg.nonlinear_margin \
                        else s_lin
                    struct_r2 = max(s_lin_r2, s_nl_r2)
                    struct_est.fit(Xs, ys)

            self.models[name] = NodeModel(
                name, parents, kind, est, resid, r2, support, y, clip,
                structural_estimator=struct_est,
                structural_parents=struct_parents,
                structural_r2=struct_r2,
                structural_differenced=integrator)
            fits[name] = {"kind": kind, "r2": round(r2, 4),
                          "linear_r2": round(lin_r2, 4),
                          "nonlinear_r2": round(nl_r2, 4),
                          "structural_r2": round(struct_r2, 4),
                          "n_parents": len(parents) - 1}

        self.report_ = {
            "n_nodes": len(self.models),
            "n_roots": sum(1 for m in self.models.values() if m.kind == "root"),
            "fits": fits,
            "mean_r2": round(float(np.mean([f["r2"] for f in fits.values()])), 4)
            if fits else 0.0,
            "weak_nodes": [k for k, f in fits.items() if f["r2"] < 0.3],
        }
        return self

    # -------------------------------------------------------- rollout

    def _rollout(self, window: pd.DataFrame, interventions: list[Intervention],
                 noise_source: dict[str, np.ndarray] | None, seed: int,
                 add_noise: bool) -> dict[str, np.ndarray]:
        """Advance every candidate intervention through time together.

        Each intervention is a row in a batch, so one timestep costs a
        single vectorised `predict` per node instead of one call per
        scenario. Counterfactual attribution and the intervention search
        both evaluate dozens of hypotheticals, and doing them one at a time
        is the difference between a couple of seconds and several minutes.

        `noise_source` supplies per-node residuals recovered by abduction;
        when it is None the residuals are resampled, which gives a forward
        simulation rather than a counterfactual.
        """
        B = len(interventions)
        steps = len(window)
        warm = self.cfg.max_lag + 1
        rng = np.random.default_rng(seed)

        state = {c: np.zeros((B, steps)) for c in self.columns}
        for c in self.columns:
            base = window[c].to_numpy(dtype=float) if c in window.columns \
                else np.zeros(steps)
            state[c][:, :] = base[None, :]

        forced = []
        for iv in interventions:
            forced.append(({} if iv is None else iv.assignments,
                           0 if iv is None else iv.start))

        drawn: dict[str, np.ndarray] = {}
        if add_noise and noise_source is None:
            for name, m in self.models.items():
                if m.kind != "root" and len(m.residuals) > 1:
                    drawn[name] = m.residuals[
                        rng.integers(0, len(m.residuals), size=(B, steps))]

        for t in range(warm, steps):
            for name in self.order:
                m = self.models[name]

                mask = np.zeros(B, dtype=bool)
                values = np.zeros(B)
                for b, (assign, start_at) in enumerate(forced):
                    if name in assign and t >= start_at:
                        mask[b] = True
                        lo, hi = m.support
                        values[b] = float(np.clip(assign[name], lo, hi))
                if mask.any():
                    state[name][mask, t] = values[mask]
                if m.kind == "root" or mask.all():
                    continue

                X = np.column_stack([
                    state[p][:, max(t - lag, 0)] for p, lag in m.parents
                ])
                pred = m.predict(X)
                if noise_source is not None:
                    pred = pred + noise_source[name][t]
                elif name in drawn:
                    pred = pred + drawn[name][:, t]
                if m.clip:
                    pred = np.clip(pred, *m.clip)
                state[name][~mask, t] = pred[~mask]

        return state

    def _abduct(self, episode: pd.DataFrame) -> dict[str, np.ndarray]:
        """Recover the realised noise term of every node in this episode."""
        steps = len(episode)
        noise: dict[str, np.ndarray] = {}
        for name, m in self.models.items():
            if m.kind == "root" or name not in episode.columns:
                noise[name] = np.zeros(steps)
                continue
            X = np.nan_to_num(self._design(episode, m.parents), nan=0.0)
            noise[name] = episode[name].to_numpy(dtype=float) - m.predict(X)
        return noise

    def structural_residuals(self, episode: pd.DataFrame) -> dict[str, np.ndarray]:
        """Departure of each node from what its parents alone predict."""
        steps = len(episode)
        out: dict[str, np.ndarray] = {}
        for name, m in self.models.items():
            if (m.structural_estimator is None or name not in episode.columns
                    or not m.structural_parents):
                out[name] = np.zeros(steps)
                continue
            X = np.nan_to_num(self._design(episode, m.structural_parents), nan=0.0)
            pred = np.asarray(m.structural_estimator.predict(X), dtype=float)
            actual = episode[name].to_numpy(dtype=float)
            if m.structural_differenced:
                actual = np.concatenate([[0.0], np.diff(actual)])
            out[name] = actual - pred
        return out

    # -------------------------------------------------------- simulate

    def simulate(self, steps: int = 400, intervention: Intervention | None = None,
                 seed: int = 0, start: int | None = None,
                 noise: bool = True, exogenous: pd.DataFrame | None = None
                 ) -> pd.DataFrame:
        """Roll the twin forward.

        Exogenous conditions are replayed from a real window of history so
        the scenario stays physically plausible; only the endogenous
        response is re-derived.
        """
        assert self.history_ is not None, "fit() first"
        hist = self.history_
        rng = np.random.default_rng(seed)

        if exogenous is None:
            if start is None:
                start = int(rng.integers(0, max(1, len(hist) - steps - 1)))
            start = max(0, min(start, len(hist) - steps))
            window = hist.iloc[start:start + steps]
        else:
            window = exogenous.iloc[:steps]

        state = self._rollout(window, [intervention], None, seed, noise)
        return pd.DataFrame({c: v[0] for c, v in state.items()},
                            index=window.index)

    def simulate_batch(self, window: pd.DataFrame,
                       interventions: list[Intervention], seed: int = 0,
                       noise: bool = True) -> list[pd.DataFrame]:
        state = self._rollout(window, interventions, None, seed, noise)
        return [pd.DataFrame({c: v[b] for c, v in state.items()},
                             index=window.index)
                for b in range(len(interventions))]

    # ---------------------------------------------------- counterfactual

    def counterfactual(self, episode: pd.DataFrame, intervention: Intervention,
                       seed: int = 0) -> pd.DataFrame:
        """Abduction -> action -> prediction on one concrete episode."""
        return self.counterfactual_batch(episode, [intervention], seed)[0]

    def counterfactual_batch(self, episode: pd.DataFrame,
                             interventions: list[Intervention], seed: int = 0
                             ) -> list[pd.DataFrame]:
        """Counterfactuals for many interventions on the same episode.

        Rather than asking what happens on average, this reconstructs the
        exact noise terms that generated the observed episode, holds them
        fixed, changes one thing, and replays. Everything untouched by the
        intervention stays exactly as it was, which makes the answer about
        *this* failure rather than a typical one.
        """
        assert self.history_ is not None, "fit() first"
        noise = self._abduct(episode)
        state = self._rollout(episode, interventions, noise, seed, False)
        return [pd.DataFrame({c: v[b] for c, v in state.items()},
                             index=episode.index)
                for b in range(len(interventions))]

    # ------------------------------------------------------------ risk

    def risk(self, frame: pd.DataFrame) -> float:
        """Fraction of the window in violation."""
        kpi = self.cfg.kpi
        if not kpi or kpi not in frame:
            return float("nan")
        s = frame[kpi].to_numpy(dtype=float)
        if self.cfg.failure_direction == "above":
            return float((s > self.cfg.failure_threshold).mean())
        return float((s < self.cfg.failure_threshold).mean())

    def soft_risk(self, frame: pd.DataFrame, temperature: float = 0.08) -> float:
        """Smooth surrogate of `risk`, for optimisation.

        A hard indicator is flat almost everywhere, which gives the
        intervention search no gradient to follow and makes near-misses
        indistinguishable from comfortable passes.
        """
        kpi = self.cfg.kpi
        if not kpi or kpi not in frame:
            return float("nan")
        s = frame[kpi].to_numpy(dtype=float)
        thr = self.cfg.failure_threshold
        scale = max(abs(thr), 1e-6) * temperature
        z = (s - thr) / scale
        if self.cfg.failure_direction != "above":
            z = -z
        return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))))

    # ------------------------------------------------------------ misc

    def support_of(self, name: str) -> tuple[float, float]:
        m = self.models.get(name)
        return m.support if m else (-np.inf, np.inf)

    def ancestors(self, name: str) -> set[str]:
        return set(nx.ancestors(self.graph, name)) if self.graph else set()

    def descendants(self, name: str) -> set[str]:
        return set(nx.descendants(self.graph, name)) if self.graph else set()

    def fits_frame(self) -> pd.DataFrame:
        rows = [{"node": k, **v} for k, v in self.report_.get("fits", {}).items()]
        df = pd.DataFrame(rows)
        return df.sort_values("r2").reset_index(drop=True) if len(df) else df
