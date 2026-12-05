"""Data access for the UI.

Two interchangeable backends: an in-process engine (one command to run, no
server) and the REST API (proves the service contract). The UI is written
against this interface and does not care which is in use.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd
import requests

from fulcrum.engine import CausalTwin, EngineConfig
from fulcrum.explain import RootCauseAnalyzer
from fulcrum.scenarios import registry


class TwinClient(Protocol):
    def scenarios(self) -> list[dict]: ...
    def summary(self, key: str) -> dict: ...
    def graph(self, key: str) -> dict: ...
    def effects(self, key: str) -> pd.DataFrame: ...
    def diagnose(self, key: str) -> dict: ...
    def recommend(self, key: str, tolerance: float, max_knobs: int) -> dict: ...
    def simulate(self, key: str, assignments: dict[str, float]) -> dict: ...
    def series(self, key: str, columns: list[str], last: int) -> pd.DataFrame: ...
    def update(self, key: str, n: int, seed: int) -> dict: ...


class LocalClient:
    """Runs the engine inside the Streamlit process."""

    def __init__(self, n: int = 3000, seed: int = 1):
        self.n, self.seed = n, seed
        self._twins: dict[str, CausalTwin] = {}

    def twin(self, key: str) -> CausalTwin:
        if key not in self._twins:
            t = CausalTwin.from_scenario(key, n=self.n, seed=self.seed,
                                         config=EngineConfig())
            t.fit()
            self._twins[key] = t
        return self._twins[key]

    def scenarios(self) -> list[dict]:
        return registry.describe()

    def summary(self, key: str) -> dict:
        return self.twin(key).summary()

    def graph(self, key: str) -> dict:
        return self.twin(key).graph_payload()

    def effects(self, key: str) -> pd.DataFrame:
        return self.twin(key).effects()

    def diagnose(self, key: str) -> dict:
        t = self.twin(key)
        causes = t.diagnose()
        return {
            "kpi": t.cfg.kpi,
            "episode_risk": t.scm.risk(t.episode()),
            "reference_risk": t.scm.risk(t.reference()),
            "narrative": RootCauseAnalyzer.narrative(causes, t.cfg.kpi),
            "causes": [c.to_dict() for c in causes],
        }

    def recommend(self, key: str, tolerance: float, max_knobs: int) -> dict:
        t = self.twin(key)
        t.cfg.recommend.tolerance = tolerance
        t.cfg.recommend.max_knobs = max_knobs
        recs = t.recommend(top_k=6, refresh=True)
        return {"recommendations": [r.to_dict() for r in recs],
                "search_trace": getattr(t, "recommend_trace", [])}

    def simulate(self, key: str, assignments: dict[str, float]) -> dict:
        t = self.twin(key)
        out = t.simulate_intervention(assignments)
        kpi = t.cfg.kpi
        return {
            "baseline_risk": out["baseline_risk"],
            "post_risk": out["post_risk"],
            "risk_reduction": out["risk_reduction"],
            "channels": out["channels"],
            "kpi_before": out["before"][kpi].tolist(),
            "kpi_after": out["after"][kpi].tolist(),
        }

    def series(self, key: str, columns: list[str], last: int = 600) -> pd.DataFrame:
        f = self.twin(key).panel.frame
        cols = [c for c in columns if c in f.columns]
        return f[cols].iloc[-last:]

    def episode_bounds(self, key: str) -> tuple[int, int]:
        t = self.twin(key)
        return len(t.panel.frame) - t.cfg.episode_length, len(t.panel.frame)

    def variables(self, key: str) -> dict:
        return self.twin(key).variables

    def kpi_info(self, key: str) -> tuple[str, float, str]:
        t = self.twin(key)
        return t.cfg.kpi, t.cfg.failure_threshold, t.cfg.failure_direction

    def update(self, key: str, n: int, seed: int) -> dict:
        t = self.twin(key)
        sc = t.scenario
        frame = sc.simulate(n=n, seed=seed)
        return t.update(sc.emit_streams(frame, seed=seed))


class ApiClient:
    """Talks to the FastAPI service."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: int = 600):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, **params) -> Any:
        r = requests.get(f"{self.base}{path}", params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, payload: dict) -> Any:
        r = requests.post(f"{self.base}{path}", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def scenarios(self) -> list[dict]:
        return self._get("/scenarios")["scenarios"]

    def summary(self, key: str) -> dict:
        return self._get(f"/twin/{key}/summary")

    def graph(self, key: str) -> dict:
        return self._get(f"/twin/{key}/graph")

    def effects(self, key: str) -> pd.DataFrame:
        return pd.DataFrame(self._get(f"/twin/{key}/effects")["rows"])

    def diagnose(self, key: str) -> dict:
        return self._get(f"/twin/{key}/diagnose")

    def recommend(self, key: str, tolerance: float, max_knobs: int) -> dict:
        return self._post(f"/twin/{key}/recommend",
                          {"tolerance": tolerance, "max_knobs": max_knobs,
                           "top_k": 6})

    def simulate(self, key: str, assignments: dict[str, float]) -> dict:
        return self._post(f"/twin/{key}/simulate", {"assignments": assignments})

    def series(self, key: str, columns: list[str], last: int = 600) -> pd.DataFrame:
        d = self._get(f"/twin/{key}/series", columns=",".join(columns), last=last)
        return pd.DataFrame(d["columns"], index=pd.to_datetime(d["index"]))

    def kpi_info(self, key: str) -> tuple[str, float, str]:
        s = self.summary(key)
        return s["kpi"], s["threshold"], s["direction"]

    def variables(self, key: str) -> dict:
        return {n["id"]: n for n in self.graph(key)["nodes"]}

    def update(self, key: str, n: int, seed: int) -> dict:
        return self._post(f"/twin/{key}/update", {"n": n, "seed": seed})
