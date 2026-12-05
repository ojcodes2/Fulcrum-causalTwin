"""Root-cause attribution: answering *why* this failure happened.

Three signals are combined, because each is wrong on its own.

1. **Deviation** - how abnormal the variable looks. Necessary but almost
   useless alone: in a connected system, everything downstream of a fault
   looks abnormal, and the loudest signal is usually a symptom.

2. **Structural residual** - how far the variable sits from what its *own
   parents* predict. This is the localiser. A victim of an upstream fault
   is perfectly consistent with its inputs: it is behaving exactly as it
   should given what it was fed. The broken component is the one that
   violates its own equation, and that is where the fault physically lives.

3. **Counterfactual necessity and sufficiency** - would the failure have
   been avoided had this variable stayed nominal, and is pushing this
   variable alone enough to cause the failure? These turn a diagnosis into
   something testable.

Ranking by deviation alone reproduces the dashboard everyone already has.
It is the residual that separates cause from consequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from fulcrum.core.types import Intervention, RootCause
from fulcrum.scm.model import StructuralCausalModel


@dataclass
class AttributionConfig:
    # Residual z-score above which a node is treated as intrinsically
    # faulty. Two sigma against the channel's own healthy residual spread
    # is the usual anomaly convention, and it stays conservative here: a
    # genuine fault typically lands at 3-8 sigma, while variables that are
    # merely downstream of one rarely clear 1.
    residual_threshold: float = 2.0
    # Deviation below which a variable is simply not interesting.
    deviation_floor: float = 0.75
    max_candidates: int = 14
    counterfactual: bool = True
    seed: int = 0


class RootCauseAnalyzer:
    def __init__(self, scm: StructuralCausalModel, graph: nx.DiGraph,
                 config: AttributionConfig | None = None):
        self.scm = scm
        self.graph = graph
        self.cfg = config or AttributionConfig()

    # ------------------------------------------------------------------

    def _baseline_stats(self, reference: pd.DataFrame) -> dict[str, tuple[float, float]]:
        return {c: (float(reference[c].mean()), float(reference[c].std() + 1e-12))
                for c in reference.columns}

    def analyze(self, episode: pd.DataFrame, reference: pd.DataFrame
                ) -> list[RootCause]:
        """Rank variables by their responsibility for the failure in `episode`.

        `reference` is a healthy stretch of the same system, used to define
        what "normal" means for each channel.
        """
        scm, G, cfg = self.scm, self.graph, self.cfg
        stats = self._baseline_stats(reference)
        kpi = scm.cfg.kpi

        # --- structural residuals during the episode -------------------
        noise = scm.structural_residuals(episode)
        ref_noise = scm.structural_residuals(reference)

        rows: list[dict] = []
        for name in scm.columns:
            if name == kpi or name not in episode.columns:
                continue
            mu, sd = stats.get(name, (0.0, 1.0))
            obs = float(episode[name].mean())
            dev = (obs - mu) / sd

            m = scm.models.get(name)
            if m is None or m.kind == "root" or not m.structural_parents:
                res_z = 0.0
            else:
                rn = ref_noise.get(name)
                base_sd = float(np.std(rn)) if rn is not None and len(rn) > 2 else 1.0
                base_mu = float(np.mean(rn)) if rn is not None and len(rn) > 2 else 0.0
                res_z = (float(np.mean(noise[name])) - base_mu) / (base_sd + 1e-12)

            rows.append({"name": name, "obs": obs, "nominal": mu, "sd": sd,
                         "dev": dev, "res": res_z})

        # Focus the expensive counterfactual work on plausible suspects.
        rows.sort(key=lambda r: (abs(r["res"]), abs(r["dev"])), reverse=True)
        suspects = [r for r in rows
                    if abs(r["dev"]) >= cfg.deviation_floor
                    or abs(r["res"]) >= cfg.residual_threshold]
        suspects = suspects[: cfg.max_candidates] or rows[:6]

        # --- counterfactual necessity ----------------------------------
        base_risk = scm.risk(episode)
        necessity = {r["name"]: 0.0 for r in rows}
        sufficiency = {r["name"]: 0.0 for r in rows}

        if cfg.counterfactual and suspects:
            # Necessity: hold this variable at its healthy mean for the
            # whole episode, keep every other noise term exactly as it was.
            ivs = [Intervention({r["name"]: r["nominal"]}, 0, f"nominal:{r['name']}")
                   for r in suspects]
            outs = scm.counterfactual_batch(episode, ivs, seed=cfg.seed)
            for r, frame in zip(suspects, outs):
                risk = scm.risk(frame)
                necessity[r["name"]] = float(np.clip(
                    (base_risk - risk) / max(base_risk, 1e-9), 0.0, 1.0))

            # Sufficiency: start from healthy conditions and push only this
            # variable to the value it actually took.
            ref_risk = scm.risk(reference)
            ivs2 = [Intervention({r["name"]: r["obs"]}, 0, f"observed:{r['name']}")
                    for r in suspects]
            window = reference.iloc[-len(episode):] if len(reference) >= len(episode) \
                else reference
            outs2 = scm.counterfactual_batch(window, ivs2, seed=cfg.seed)
            for r, frame in zip(suspects, outs2):
                risk = scm.risk(frame)
                sufficiency[r["name"]] = float(np.clip(risk - ref_risk, 0.0, 1.0))

        # --- assemble ---------------------------------------------------
        results: list[RootCause] = []
        for r in rows:
            name = r["name"]
            nec, suf = necessity[name], sufficiency[name]
            res_z, dev = r["res"], r["dev"]

            intrinsic = abs(res_z) >= cfg.residual_threshold
            # Blame rewards being both causally effective and structurally
            # anomalous. A pure symptom scores high on deviation and near
            # zero here.
            attribution = (0.45 * nec + 0.25 * suf
                           + 0.30 * float(np.tanh(abs(res_z) / 4.0)))

            try:
                path = nx.shortest_path(G, name, kpi) if kpi in G and name in G \
                    and nx.has_path(G, name, kpi) else []
            except nx.NetworkXException:
                path = []

            explained = []
            if not intrinsic and G.has_node(name):
                explained = [p for p in G.predecessors(name)
                             if any(abs(x["dev"]) > 1.0 and x["name"] == p
                                    for x in rows)]

            results.append(RootCause(
                variable=name, observed_value=r["obs"], nominal_value=r["nominal"],
                deviation_sigma=dev, residual_sigma=res_z, necessity=nec,
                sufficiency=suf, attribution=attribution, path_to_failure=path,
                is_root=intrinsic, explained_by=explained))

        results.sort(key=lambda x: x.attribution, reverse=True)
        return results

    # ------------------------------------------------------------------

    @staticmethod
    def to_frame(causes: list[RootCause]) -> pd.DataFrame:
        return pd.DataFrame([c.to_dict() for c in causes])

    @staticmethod
    def narrative(causes: list[RootCause], kpi: str, top: int = 3) -> str:
        """A short written explanation of the diagnosis."""
        roots = [c for c in causes if c.is_root][:top]
        symptoms = [c for c in causes
                    if not c.is_root and abs(c.deviation_sigma) > 1.5][:top]
        lines = []
        if roots:
            r = roots[0]
            lines.append(
                f"{r.variable} broke its own structural equation "
                f"({r.residual_sigma:+.1f}s from what its inputs predict), which "
                f"marks it as the origin rather than a consequence. Holding it at "
                f"its healthy value of {r.nominal_value:.3g} removes "
                f"{r.necessity:.0%} of the {kpi} risk in this episode."
            )
            for extra in roots[1:]:
                lines.append(
                    f"{extra.variable} is also intrinsically faulty "
                    f"({extra.residual_sigma:+.1f}s residual, "
                    f"{extra.necessity:.0%} necessity)."
                )
        else:
            lines.append(
                "No channel violates its own equation, so the failure is most "
                "likely driven by an unusual but legitimate combination of "
                "operating conditions rather than a component fault."
            )
        if symptoms:
            names = ", ".join(
                f"{s.variable} ({s.deviation_sigma:+.1f}s)" for s in symptoms)
            lines.append(
                f"Downstream symptoms, consistent with their inputs and therefore "
                f"not worth acting on directly: {names}."
            )
        return " ".join(lines)
