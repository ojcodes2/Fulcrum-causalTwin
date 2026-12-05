"""Ensemble causal discovery with stability selection.

No single discovery algorithm is trustworthy on real industrial data, so we
run several, resample the data in blocks, and keep only the structure that
survives. An edge reported by one method on one subsample is noise; an edge
reported by three methods across most subsamples is a finding.

The output is a DAG whose edges carry a calibrated confidence and a full
provenance record of which method voted for them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from fulcrum.core.types import Edge, KnowledgeBase, Panel
from fulcrum.discovery import methods as M


@dataclass
class DiscoveryConfig:
    alpha: float = 0.01
    max_lag: int = 3
    n_bootstrap: int = 3
    block_size: int = 120
    subsample_frac: float = 0.8
    # Minimum fused confidence for an edge to be kept.
    edge_threshold: float = 0.45
    # Minimum fraction of bootstraps an edge must appear in.
    stability_threshold: float = 0.5
    # Per-method reliability, used as a noisy-OR weight. Read as "if this
    # method alone asserts the edge with full strength, how confident am I?"
    method_weights: dict[str, float] = field(
        default_factory=lambda: {"spr": 0.90, "pc": 0.70, "lingam": 0.45,
                                 "granger": 0.45}
    )
    # A method counts as "voting" for an edge above this effective score.
    vote_floor: float = 0.20
    use_spr: bool = True
    use_pc: bool = True
    use_lingam: bool = True
    use_granger: bool = True
    max_parents: int = 6
    random_state: int = 0


def _block_subsample(n: int, block: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Moving-block resample. Preserves local temporal structure, which
    plain row sampling would destroy and Granger depends on."""
    block = max(1, min(block, n))
    n_blocks = max(1, int(np.ceil(n * frac / block)))
    starts = rng.integers(0, max(1, n - block), size=n_blocks)
    idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])
    return np.sort(np.unique(idx))


class CausalDiscovery:
    def __init__(self, config: DiscoveryConfig | None = None,
                 knowledge: KnowledgeBase | None = None):
        self.cfg = config or DiscoveryConfig()
        self.kb = knowledge or KnowledgeBase()
        self.report_: dict = {}
        self.method_results_: list[M.MethodResult] = []

    # ------------------------------------------------------------------

    def _run_methods(self, data: pd.DataFrame, data_raw: pd.DataFrame,
                     healthy: pd.DataFrame | None = None,
                     healthy_raw: pd.DataFrame | None = None
                     ) -> list[M.MethodResult]:
        """Run each method on whichever view of the data suits it.

        `both` means the method is evaluated on several views and keeps the
        strongest score per edge, so no view's blind spot is fatal:

        * **rank** straightens monotone curvature,
        * **raw** preserves tail-triggered effects,
        * **healthy** restricts to non-failing operation, because a large
          unmodelled fault adds so much variance to the channel it hits
          that the channel's ordinary parents stop looking explanatory at
          all. Learning normal structure from normal operation recovers
          them.
        """
        out: list[M.MethodResult] = []
        jobs: list[tuple[str, str, object]] = []
        if self.cfg.use_spr:
            jobs.append(("spr", "both", lambda d: M.parent_regression_scores(
                d, self.kb.allows, max_lag=min(self.cfg.max_lag, 2))))
        if self.cfg.use_pc:
            jobs.append(("pc", "rank",
                         lambda d: (M.pc_scores(d, self.cfg.alpha), {})))
        if self.cfg.use_lingam:
            # Needs non-Gaussian marginals to identify direction at all.
            jobs.append(("lingam", "raw", lambda d: (M.lingam_scores(d), {})))
        if self.cfg.use_granger:
            jobs.append(("granger", "both",
                         lambda d: M.granger_scores(d, self.cfg.max_lag)))

        for name, view, fn in jobs:
            t0 = time.time()
            try:
                if view == "both":
                    views = [data, data_raw]
                    if healthy is not None and len(healthy) > 300:
                        views += [healthy, healthy_raw]
                    scores, lags = {}, {}
                    for v_ in views:
                        s_, l_ = fn(v_)
                        for e, val in s_.items():
                            scores[e] = max(scores.get(e, 0.0), val)
                        lags = {**l_, **lags}
                else:
                    scores, lags = fn(data_raw if view == "raw" else data)
                out.append(M.MethodResult(name, scores, lags,
                                          self.cfg.method_weights.get(name, 1.0),
                                          None, time.time() - t0))
            except Exception as exc:  # a failing method must not kill the run
                out.append(M.MethodResult(name, {}, {}, 0.0,
                                          f"{type(exc).__name__}: {exc}",
                                          time.time() - t0))
        return out

    # ------------------------------------------------------------------

    def fit(self, panel: Panel, columns: list[str] | None = None,
            healthy_mask: np.ndarray | None = None) -> nx.DiGraph:
        # Engineered columns (lags, event-recency decays) are features for
        # the SCM, not nodes of the physical graph. Including them would
        # manufacture edges between a channel and its own transform.
        cols = columns or [c for c in panel.frame.columns
                           if c not in panel.derived_from
                           and "__lag" not in c
                           and panel.frame[c].std() > 1e-10]
        raw = panel.frame[cols]
        # Two views of the same data, because the methods want opposite
        # things. The rank view straightens monotone curvature and makes the
        # Fisher-Z test in PC valid. But it compresses the tails, which
        # erases relationships that only switch on at an extreme -- a GC
        # pause is flat until heap occupancy passes ~85%, and ranking turns
        # that 0.81 correlation into 0.03. It also destroys the
        # non-Gaussianity that DirectLiNGAM relies on to orient edges.
        data, diffed = M.prepare(raw, gaussianize=True)
        data_raw, _ = M.prepare(raw, difference=diffed, gaussianize=False)

        healthy = healthy_raw = None
        if healthy_mask is not None and healthy_mask.sum() > 300:
            healthy = data[healthy_mask]
            healthy_raw = data_raw[healthy_mask]

        rng = np.random.default_rng(self.cfg.random_state)
        n = len(data)

        # method -> edge -> list of scores across bootstraps
        acc: dict[str, dict[tuple[str, str], list[float]]] = {}
        lag_acc: dict[tuple[str, str], list[int]] = {}
        timings: dict[str, float] = {}
        errors: dict[str, str] = {}

        n_runs = max(1, self.cfg.n_bootstrap)
        for b in range(n_runs):
            if n_runs == 1:
                sub, sub_raw = data, data_raw
                h, h_raw = healthy, healthy_raw
            else:
                idx = _block_subsample(n, self.cfg.block_size,
                                       self.cfg.subsample_frac, rng)
                sub, sub_raw = data.iloc[idx], data_raw.iloc[idx]
                h, h_raw = healthy, healthy_raw
            for res in self._run_methods(sub, sub_raw, h, h_raw):
                timings[res.name] = timings.get(res.name, 0.0) + res.seconds
                if res.error:
                    errors[res.name] = res.error
                    continue
                bucket = acc.setdefault(res.name, {})
                for e, s in res.scores.items():
                    bucket.setdefault(e, []).append(s)
                for e, L in res.lags.items():
                    lag_acc.setdefault(e, []).append(L)

        # ---- fuse -----------------------------------------------------
        all_edges = {e for bucket in acc.values() for e in bucket}
        fused: dict[tuple[str, str], Edge] = {}

        for (src, tgt) in all_edges:
            if not self.kb.allows(src, tgt):
                continue
            # Noisy-OR fusion: each method is an independent noisy witness.
            # Averaging instead would let methods that stayed silent dilute a
            # confident one, which is wrong -- silence from a method blind to
            # this kind of edge is not evidence against it. Agreement still
            # compounds, because disbelief multiplies.
            evidence, stabilities, disbelief = {}, [], 1.0
            votes = 0
            for mname, bucket in acc.items():
                vals = bucket.get((src, tgt), [])
                stability = len(vals) / n_runs
                mean_score = float(np.mean(vals)) if vals else 0.0
                # An edge only counts for a method if it was reproducible.
                effective = mean_score * stability
                w = self.cfg.method_weights.get(mname, 1.0)
                evidence[mname] = round(effective, 4)
                disbelief *= 1.0 - np.clip(w * effective, 0.0, 0.999)
                stabilities.append(stability)
                if effective >= self.cfg.vote_floor:
                    votes += 1

            conf = float(1.0 - disbelief)
            evidence["consensus"] = float(votes)
            if max(stabilities, default=0.0) < self.cfg.stability_threshold:
                continue
            lags = lag_acc.get((src, tgt), [])
            lag = int(round(float(np.median(lags)))) if lags else 0
            fused[(src, tgt)] = Edge(src, tgt, lag=lag, confidence=float(conf),
                                     evidence=evidence, origin="discovered")

        # ---- domain priors --------------------------------------------
        for (src, tgt) in self.kb.required_edges:
            if src in cols and tgt in cols:
                e = fused.get((src, tgt))
                if e is None:
                    fused[(src, tgt)] = Edge(src, tgt, 0, 1.0,
                                             {"prior": 1.0}, origin="prior")
                else:
                    e.confidence = max(e.confidence, 0.95)
                    e.evidence["prior"] = 1.0
                    e.origin = "prior"

        kept = {k: e for k, e in fused.items() if e.confidence >= self.cfg.edge_threshold}

        # ---- resolve two-cycles ---------------------------------------
        for (a, b) in list(kept):
            if (a, b) not in kept or (b, a) not in kept:
                continue  # already resolved from the other side
            if kept[(a, b)].confidence >= kept[(b, a)].confidence:
                kept.pop((b, a))
            else:
                kept.pop((a, b))

        # ---- cap in-degree --------------------------------------------
        by_target: dict[str, list[Edge]] = {}
        for e in kept.values():
            by_target.setdefault(e.target, []).append(e)
        allowed: set[tuple[str, str]] = set()
        for tgt, edges in by_target.items():
            edges.sort(key=lambda e: e.confidence, reverse=True)
            for e in edges[: self.cfg.max_parents]:
                allowed.add(e.key()[:2])
        kept = {k: e for k, e in kept.items() if k in allowed}

        # ---- enforce acyclicity on the contemporaneous subgraph -------
        # Only lag-0 edges must form a DAG. A lagged edge pointing "back"
        # is not a contradiction: tool wear triggers maintenance, and
        # maintenance resets tool wear one step later. Forbidding that would
        # delete real feedback loops, so cycles are allowed as long as time
        # resolves them.
        G = nx.DiGraph()
        G.add_nodes_from(cols)
        contemp = nx.DiGraph()
        contemp.add_nodes_from(cols)
        dropped_cycles = []
        for (src, tgt), e in sorted(kept.items(),
                                    key=lambda kv: kv[1].confidence, reverse=True):
            if e.lag == 0:
                contemp.add_edge(src, tgt)
                if not nx.is_directed_acyclic_graph(contemp):
                    contemp.remove_edge(src, tgt)
                    dropped_cycles.append((src, tgt))
                    continue
            G.add_edge(src, tgt, **e.to_dict(), edge=e)

        self.method_results_ = []
        self.report_ = {
            "columns": cols,
            "differenced": [c for c, v in diffed.items() if v],
            "n_bootstrap": n_runs,
            "candidate_edges": len(all_edges),
            "kept_edges": G.number_of_edges(),
            "dropped_for_cycles": dropped_cycles,
            "method_seconds": {k: round(v, 2) for k, v in timings.items()},
            "method_errors": errors,
            "method_edge_counts": {k: len(v) for k, v in acc.items()},
        }
        return G

    # ------------------------------------------------------------------

    @staticmethod
    def edges_frame(G: nx.DiGraph) -> pd.DataFrame:
        rows = []
        for _, _, d in G.edges(data=True):
            e: Edge = d["edge"]
            row = {"source": e.source, "target": e.target, "lag": e.lag,
                   "confidence": e.confidence, "origin": e.origin}
            row.update({f"ev_{k}": v for k, v in e.evidence.items()})
            rows.append(row)
        df = pd.DataFrame(rows)
        return df.sort_values("confidence", ascending=False).reset_index(drop=True) if len(df) else df


# --------------------------------------------------------------------------
# scoring against a known DAG
# --------------------------------------------------------------------------

def score_graph(G: nx.DiGraph, true_edges: list[tuple[str, str]],
                nodes: list[str] | None = None) -> dict:
    """Structural metrics. Honest reporting beats a pretty picture."""
    nodes = nodes or list(G.nodes)
    truth = {(a, b) for a, b in true_edges if a in nodes and b in nodes}
    pred = {(a, b) for a, b in G.edges if a in nodes and b in nodes}

    tp = len(truth & pred)
    fp = len(pred - truth)
    fn = len(truth - pred)
    reversed_ = len({(a, b) for (a, b) in pred - truth if (b, a) in truth})

    precision = tp / max(len(pred), 1)
    recall = tp / max(len(truth), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    # Skeleton (orientation-agnostic) view.
    s_truth = {frozenset(e) for e in truth}
    s_pred = {frozenset(e) for e in pred}
    s_tp = len(s_truth & s_pred)
    s_prec = s_tp / max(len(s_pred), 1)
    s_rec = s_tp / max(len(s_truth), 1)

    return {
        "n_true_edges": len(truth),
        "n_pred_edges": len(pred),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "reversed": reversed_,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "shd": fp + fn,
        "skeleton_precision": round(s_prec, 4),
        "skeleton_recall": round(s_rec, 4),
        "skeleton_f1": round(2 * s_prec * s_rec / max(s_prec + s_rec, 1e-12), 4),
        "missing": sorted(truth - pred),
        "spurious": sorted(pred - truth),
    }
