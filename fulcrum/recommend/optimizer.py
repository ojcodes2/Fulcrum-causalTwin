"""Minimal-intervention search.

The brief asks for the *smallest* intervention that prevents the failure,
and "smallest" is doing real work in that sentence. An operator can always
fix things by rebuilding half the plant; what they need is the least
disruptive change that still clears the threshold.

So this is a constrained optimisation, not a ranking:

    minimise   (number of knobs, total effort, operational cost)
    subject to risk(do(knobs)) <= tolerance

Three rules keep the answers honest:

* Only genuinely **actionable** variables are candidates. Clamping p99
  latency would "fix" every incident and is not a thing anyone can do.
* Every proposal is evaluated by **re-simulating the twin** under `do()`,
  not by extrapolating a linear effect. Downstream consequences and
  saturation come out of the simulation for free.
* Candidate values stay inside **observed support**, because an effect
  estimated where no data exists is an extrapolation, not a prediction.

The search is greedy forward selection with a local refinement pass, which
keeps the number of simulations manageable while still finding
combinations that no single knob achieves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from fulcrum.core.types import Intervention, Recommendation, VarKind, Variable
from fulcrum.scm.model import StructuralCausalModel


@dataclass
class RecommendConfig:
    # Acceptable residual risk after intervening.
    tolerance: float = 0.10
    # Largest number of simultaneous knobs to consider.
    max_knobs: int = 3
    # Candidate settings per knob, sampled across its usable range.
    grid_points: int = 7
    # Keep proposals within this many sigma of the knob's observed mean.
    max_sigma: float = 2.5
    # Counterfactual rollouts reuse the episode's abducted noise, so they
    # are deterministic and a single pass suffices. Raise this only when
    # evaluating with resampled noise.
    n_repeats: int = 1
    horizon: int = 240
    seed: int = 0
    # Refuse to recommend a knob whose causal effect is not identified.
    require_causal_path: bool = True
    verbose: bool = False


class InterventionRecommender:
    def __init__(self, scm: StructuralCausalModel, graph: nx.DiGraph,
                 variables: dict[str, Variable],
                 config: RecommendConfig | None = None):
        self.scm = scm
        self.graph = graph
        self.variables = variables
        self.cfg = config or RecommendConfig()
        self.trace_: list[dict] = []

    # ------------------------------------------------------------------

    def candidates(self) -> list[str]:
        """Knobs an operator can actually turn that can also reach the KPI."""
        kpi = self.scm.cfg.kpi
        out = []
        for name, var in self.variables.items():
            if not var.actionable or name not in self.scm.columns or name == kpi:
                continue
            if self.cfg.require_causal_path:
                if name not in self.graph or kpi not in self.graph:
                    continue
                if not nx.has_path(self.graph, name, kpi):
                    continue
            out.append(name)
        return out

    def _grid(self, name: str, episode: pd.DataFrame) -> list[float]:
        """Settings to try for one knob, clipped to what we have seen."""
        col = episode[name] if name in episode.columns else None
        series = self.scm.models[name].observed
        mu = float(np.mean(series))
        sd = float(np.std(series)) + 1e-12
        lo_s, hi_s = self.scm.support_of(name)

        var = self.variables.get(name)
        lo = max(lo_s, mu - self.cfg.max_sigma * sd)
        hi = min(hi_s, mu + self.cfg.max_sigma * sd)
        if var and var.bounds:
            lo, hi = max(lo, var.bounds[0]), min(hi, var.bounds[1])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return []

        # Deliberately no "current value" point. Pinning a fluctuating
        # channel to its own mean is not a no-op: it strips the variance
        # that drives threshold excursions, so it scores a real risk
        # reduction at zero apparent effort and crowds out genuine fixes.
        # Doing nothing is already represented by the empty assignment.
        current = float(col.mean()) if col is not None else mu
        pts = [p for p in np.linspace(lo, hi, self.cfg.grid_points)
               if abs(p - current) > 0.02 * sd]
        return sorted({round(float(p), 6) for p in pts})

    def _effort(self, assignments: dict[str, float], episode: pd.DataFrame
                ) -> tuple[float, float]:
        """Total movement in sigma, and weighted operational cost."""
        effort = cost = 0.0
        for name, value in assignments.items():
            series = self.scm.models[name].observed
            sd = float(np.std(series)) + 1e-12
            current = float(episode[name].mean()) if name in episode.columns \
                else float(np.mean(series))
            d = abs(value - current) / sd
            effort += d
            var = self.variables.get(name)
            cost += d * (var.cost_per_sigma if var else 1.0)
        return effort, cost

    # ------------------------------------------------------------------

    def _evaluate(self, episode: pd.DataFrame,
                  assignment_list: list[dict[str, float]]
                  ) -> list[tuple[float, float, pd.DataFrame]]:
        """Risk and smooth risk for a batch of candidate interventions."""
        if not assignment_list:
            return []
        ivs = [Intervention(a, 0, "") for a in assignment_list]
        agg: list[list[float]] = [[] for _ in assignment_list]
        soft: list[list[float]] = [[] for _ in assignment_list]
        frames: list[pd.DataFrame] = [None] * len(assignment_list)  # type: ignore

        for rep in range(max(1, self.cfg.n_repeats)):
            outs = self.scm.counterfactual_batch(episode, ivs,
                                                 seed=self.cfg.seed + rep)
            for i, fr in enumerate(outs):
                agg[i].append(self.scm.risk(fr))
                soft[i].append(self.scm.soft_risk(fr))
                if frames[i] is None:
                    frames[i] = fr
        return [(float(np.mean(a)), float(np.mean(s)), f)
                for a, s, f in zip(agg, soft, frames)]

    # ------------------------------------------------------------------

    def recommend(self, episode: pd.DataFrame, top_k: int = 5
                  ) -> list[Recommendation]:
        cfg = self.cfg
        knobs = self.candidates()
        self.trace_ = []
        if not knobs:
            return []

        base_risk, base_soft, _ = self._evaluate(episode, [{}])[0]

        chosen: dict[str, float] = {}
        best_soft = base_soft
        pool: list[tuple[dict[str, float], float, float, pd.DataFrame]] = []

        # ---- greedy forward selection ---------------------------------
        for depth in range(cfg.max_knobs):
            proposals: list[dict[str, float]] = []
            for name in knobs:
                if name in chosen:
                    continue
                for value in self._grid(name, episode):
                    proposals.append({**chosen, name: value})
            if not proposals:
                break

            scored = self._evaluate(episode, proposals)
            for assign, (risk, soft, frame) in zip(proposals, scored):
                pool.append((assign, risk, soft, frame))

            # Pick the single best addition by smooth risk, which still
            # discriminates once the hard risk has already hit zero.
            idx = int(np.argmin([s for _, s in zip(proposals, [x[1] for x in scored])]))
            best_assign = proposals[idx]
            best_risk, best_new_soft, _ = scored[idx]

            self.trace_.append({
                "depth": depth + 1, "evaluated": len(proposals),
                "best": dict(best_assign), "risk": round(best_risk, 4),
                "soft_risk": round(best_new_soft, 4),
            })

            # Stop adding knobs once the extra one buys almost nothing.
            if best_new_soft > best_soft - 0.01 and depth > 0:
                break
            chosen, best_soft = dict(best_assign), best_new_soft
            if best_risk <= cfg.tolerance and depth >= 0:
                break

        # ---- assemble ranked recommendations ---------------------------
        recs: list[Recommendation] = []
        seen: set[tuple] = set()
        for assign, risk, soft, frame in pool:
            if not assign:
                continue
            key = tuple(sorted((k, round(v, 4)) for k, v in assign.items()))
            if key in seen:
                continue
            seen.add(key)
            effort, cost = self._effort(assign, episode)
            side = self._side_effects(episode, frame, set(assign))
            recs.append(Recommendation(
                intervention=Intervention(assign, 0, self._label(assign, episode)),
                baseline_risk=base_risk, post_risk=risk,
                risk_reduction=base_risk - risk, cost=cost,
                n_knobs=len(assign), effort_sigma=effort,
                feasible=risk <= cfg.tolerance,
                side_effects=side,
                rationale=self._rationale(assign, episode, base_risk, risk),
            ))

        # When something clears the tolerance, "smallest" is the objective:
        # fewest knobs, least movement, and only then most relief. When
        # nothing clears it, that ordering would surface a tiny useless
        # tweak, so fall back to ranking by how much risk is actually
        # removed and report honestly that the target was not reached.
        feasible = [r for r in recs if r.feasible]
        if feasible:
            ranked = sorted(feasible, key=lambda r: (
                r.n_knobs, round(r.effort_sigma, 2), -r.risk_reduction))
        else:
            # Round before comparing so that proposals which are within a
            # couple of points of each other count as tied, and the tie is
            # then broken towards the smaller intervention. Otherwise a
            # third knob that buys 0.3% more relief outranks the two-knob
            # fix that does essentially the same job.
            ranked = sorted(recs, key=lambda r: (
                -round(r.risk_reduction, 2), r.n_knobs, r.effort_sigma))
        return self._dedupe(ranked, feasible_mode=bool(feasible))[:top_k]

    # ------------------------------------------------------------------

    def _dedupe(self, recs: list[Recommendation], feasible_mode: bool = True
                ) -> list[Recommendation]:
        """Keep one representative proposal per distinct knob set."""
        best: dict[tuple, Recommendation] = {}
        for r in recs:
            key = tuple(sorted(r.intervention.assignments))
            cur = best.get(key)
            if cur is None:
                best[key] = r
            elif feasible_mode:
                # Prefer the least disruptive setting that still qualifies.
                if r.feasible and (not cur.feasible
                                   or r.effort_sigma < cur.effort_sigma):
                    best[key] = r
            elif r.risk_reduction > cur.risk_reduction:
                best[key] = r
        out = list(best.values())
        if feasible_mode:
            return sorted(out, key=lambda r: (r.n_knobs, round(r.effort_sigma, 2),
                                              -r.risk_reduction))
        return sorted(out, key=lambda r: (-round(r.risk_reduction, 2), r.n_knobs,
                                          r.effort_sigma))

    def _side_effects(self, episode: pd.DataFrame, frame: pd.DataFrame,
                      touched: set[str]) -> dict[str, float]:
        """Standardised change in every channel we did not deliberately move."""
        out = {}
        for c in frame.columns:
            if c in touched:
                continue
            sd = float(episode[c].std()) + 1e-12
            delta = (float(frame[c].mean()) - float(episode[c].mean())) / sd
            if abs(delta) > 0.25:
                out[c] = float(delta)
        return dict(sorted(out.items(), key=lambda kv: -abs(kv[1]))[:8])

    def _label(self, assign: dict[str, float], episode: pd.DataFrame) -> str:
        bits = []
        for k, v in assign.items():
            cur = float(episode[k].mean()) if k in episode.columns else 0.0
            unit = self.variables[k].unit if k in self.variables else ""
            bits.append(f"{k}: {cur:.3g} -> {v:.3g}{(' ' + unit) if unit else ''}")
        return "; ".join(bits)

    def _rationale(self, assign: dict[str, float], episode: pd.DataFrame,
                   base: float, post: float) -> str:
        parts = []
        for k, v in assign.items():
            cur = float(episode[k].mean()) if k in episode.columns else 0.0
            direction = "increase" if v > cur else "reduce"
            var = self.variables.get(k)
            unit = f" {var.unit}" if var and var.unit else ""
            parts.append(f"{direction} {k} to {v:.4g}{unit}")
        action = " and ".join(parts)
        # Not .capitalize(): that would lower-case the rest of the string and
        # turn unit symbols like MB into "mb".
        action = action[:1].upper() + action[1:]
        return (f"{action}; simulated failure rate falls from "
                f"{base:.0%} to {post:.0%} over the episode.")

    # ------------------------------------------------------------------

    @staticmethod
    def to_frame(recs: list[Recommendation]) -> pd.DataFrame:
        rows = []
        for r in recs:
            rows.append({
                "action": r.intervention.label,
                "knobs": r.n_knobs,
                "effort_sigma": round(r.effort_sigma, 2),
                "cost": round(r.cost, 2),
                "baseline_risk": round(r.baseline_risk, 3),
                "post_risk": round(r.post_risk, 3),
                "risk_reduction": round(r.risk_reduction, 3),
                "feasible": r.feasible,
                "side_effects": ", ".join(
                    f"{k}{v:+.1f}s" for k, v in list(r.side_effects.items())[:3]),
            })
        return pd.DataFrame(rows)
