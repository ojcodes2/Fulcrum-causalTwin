"""FastAPI service exposing the causal digital twin.

Twins are expensive to build (structure learning plus one model per node),
so they are created once per scenario and cached in a registry. Every
endpoint returns JSON-safe primitives.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fulcrum import cache
from fulcrum.engine import CausalTwin, EngineConfig
from fulcrum.explain import RootCauseAnalyzer
from fulcrum.recommend import InterventionRecommender
from fulcrum.scenarios import registry

log = logging.getLogger("fulcrum.api")

# Twins baked into the image are restored on boot so the first visitor
# never waits on structure learning. Set FULCRUM_PRELOAD=0 to defer.
PRELOAD = os.environ.get("FULCRUM_PRELOAD", "1") != "0"
PRELOAD_N = int(os.environ.get("FULCRUM_N", "3000"))
PRELOAD_SEED = int(os.environ.get("FULCRUM_SEED", "1"))


@asynccontextmanager
async def lifespan(app_: FastAPI):
    if PRELOAD:
        for key in registry.available():
            twin = cache.load(key, PRELOAD_N, PRELOAD_SEED)
            if twin is not None:
                _TWINS[key] = twin
                log.info("restored %s from cache", key)
        if _TWINS:
            log.info("preloaded %d twin(s): %s", len(_TWINS), list(_TWINS))
        else:
            log.info("no cached twins; they will build on first request")
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Fulcrum",
    version="0.1.0",
    description=(
        "A causal digital twin: discovers why a system is failing, "
        "separates correlation from intervention, simulates what-ifs, and "
        "recommends the smallest effective fix."
    ),
)
# The dashboard is served from a different origin when the frontend is on
# a static host and the engine is not, so cross-origin requests have to be
# allowed. Defaults to "*" because this is a public read-only demo with no
# cookies or credentials; set FULCRUM_CORS_ORIGINS to lock it down.
_origins = [o.strip() for o in
            os.environ.get("FULCRUM_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_origin_regex=None if _origins != ["*"] else None,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

_TWINS: dict[str, CausalTwin] = {}
_LOCKS: dict[str, threading.Lock] = {}
_GLOBAL_LOCK = threading.Lock()

# Building a twin takes the better part of a minute (structure learning plus
# one model per node). The UI kicks off a background build and polls this.
_BUILD: dict[str, dict] = {}

# Intervention searches, which are far too slow to hold a request open.
_JOBS: dict[str, dict] = {}

_STAGES = [
    ("ingest", "Aligning heterogeneous feeds"),
    ("discover", "Discovering causal structure"),
    ("scm", "Fitting structural equations"),
    ("effects", "Separating correlation from causation"),
    ("diagnose", "Attributing root cause"),
]


def _build_worker(key: str, n: int, seed: int) -> None:
    state = _BUILD[key]
    try:
        cached = cache.load(key, n, seed)
        if cached is not None:
            _TWINS[key] = cached
            state.update(state="ready", stage="ready", step=len(_STAGES),
                         message="Twin ready (restored from cache)")
            return

        state.update(stage="ingest", step=0,
                     message=_STAGES[0][1], state="building")
        twin = CausalTwin.from_scenario(key, n=n, seed=seed,
                                        config=EngineConfig())

        state.update(stage="discover", step=1, message=_STAGES[1][1])
        twin.discover()

        state.update(stage="scm", step=2, message=_STAGES[2][1])
        twin.fit()

        state.update(stage="effects", step=3, message=_STAGES[3][1])
        twin.effects()

        state.update(stage="diagnose", step=4, message=_STAGES[4][1])
        twin.diagnose()

        _TWINS[key] = twin
        try:
            cache.save(twin, key, n, seed)
        except Exception as exc:  # a read-only filesystem must not fail a build
            log.warning("could not cache %s: %s", key, exc)
        state.update(state="ready", stage="ready", step=len(_STAGES),
                     message="Twin ready")
    except Exception as exc:  # surfaced to the UI rather than swallowed
        state.update(state="error", message=f"{type(exc).__name__}: {exc}")


def start_build(key: str, n: int = PRELOAD_N, seed: int = PRELOAD_SEED) -> dict:
    if key not in registry.available():
        raise HTTPException(404, f"unknown scenario '{key}'")
    with _GLOBAL_LOCK:
        cur = _BUILD.get(key)
        if key in _TWINS:
            return {"state": "ready", "stage": "ready", "step": len(_STAGES),
                    "total": len(_STAGES), "message": "Twin ready"}
        if cur and cur.get("state") == "building":
            return {**cur, "total": len(_STAGES)}
        _BUILD[key] = {"state": "building", "stage": "ingest", "step": 0,
                       "message": _STAGES[0][1]}
        t = threading.Thread(target=_build_worker, args=(key, n, seed),
                             daemon=True)
        t.start()
    return {**_BUILD[key], "total": len(_STAGES)}


def _jsonable(obj: Any) -> Any:
    """NumPy and pandas types are not JSON-serialisable by default."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return _jsonable(obj.replace({np.nan: None}).to_dict("records"))
    if isinstance(obj, pd.Series):
        return _jsonable(obj.to_dict())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def get_twin(key: str, n: int = PRELOAD_N, seed: int = PRELOAD_SEED) -> CausalTwin:
    """Fetch or build a twin, serialising concurrent builds per scenario."""
    if key not in registry.available():
        raise HTTPException(404, f"unknown scenario '{key}'")
    with _GLOBAL_LOCK:
        lock = _LOCKS.setdefault(key, threading.Lock())
    with lock:
        twin = _TWINS.get(key)
        if twin is None:
            twin = cache.load(key, n, seed)
        if twin is None:
            twin = CausalTwin.from_scenario(key, n=n, seed=seed,
                                            config=EngineConfig())
            twin.fit()  # discovery + SCM up front
            try:
                cache.save(twin, key, n, seed)
            except Exception as exc:
                log.warning("could not cache %s: %s", key, exc)
        _TWINS[key] = twin
        return twin


# --------------------------------------------------------------- schemas

class InterventionRequest(BaseModel):
    assignments: dict[str, float] = Field(
        ..., description="Variable -> forced value, i.e. do(X := v)")
    end: int | None = Field(None, description="Index of the episode end")


class RecommendRequest(BaseModel):
    tolerance: float = Field(0.10, ge=0.0, le=1.0,
                             description="Acceptable residual failure rate")
    max_knobs: int = Field(3, ge=1, le=5)
    top_k: int = Field(5, ge=1, le=20)


class UpdateRequest(BaseModel):
    n: int = Field(600, ge=50, le=5000,
                   description="New samples to append from the generator")
    seed: int = 99
    relearn: bool | None = None


# -------------------------------------------------------------- endpoints

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "scenarios": registry.available(),
            "built": list(_TWINS)}


@app.post("/twin/{key}/build")
def build(key: str, n: int = PRELOAD_N, seed: int = PRELOAD_SEED) -> dict:
    """Start building a twin in the background."""
    return _jsonable(start_build(key, n, seed))


@app.get("/twin/{key}/status")
def status(key: str) -> dict:
    if key in _TWINS:
        return {"state": "ready", "stage": "ready", "step": len(_STAGES),
                "total": len(_STAGES), "message": "Twin ready"}
    st = _BUILD.get(key)
    if not st:
        return {"state": "idle", "stage": "idle", "step": 0,
                "total": len(_STAGES), "message": "Not built"}
    return _jsonable({**st, "total": len(_STAGES)})


@app.get("/twin/{key}/bundle")
def bundle(key: str) -> dict:
    """Everything the dashboard needs, in one round trip."""
    twin = get_twin(key)
    kpi = twin.cfg.kpi
    causes = twin.diagnose()
    f = twin.panel.frame
    tail = f.iloc[-1500:]
    ep_start, ep_end = len(f) - twin.cfg.episode_length, len(f)

    return _jsonable({
        "summary": twin.summary(),
        "graph": twin.graph_payload(),
        "effects": twin.effects(),
        "diagnosis": {
            "kpi": kpi,
            "episode_risk": twin.scm.risk(twin.episode()),
            "reference_risk": twin.scm.risk(twin.reference()),
            "narrative": RootCauseAnalyzer.narrative(causes, kpi),
            "causes": [c.to_dict() for c in causes],
        },
        "kpi_series": {
            "values": tail[kpi].tolist(),
            "threshold": twin.cfg.failure_threshold,
            "direction": twin.cfg.failure_direction,
            "name": kpi,
            "episode_from": max(0, ep_start - (len(f) - len(tail))),
            "episode_to": ep_end - (len(f) - len(tail)),
        },
        "knobs": [
            {
                "id": name,
                "unit": var.unit,
                "description": var.description,
                "min": float(f[name].quantile(0.01)),
                "max": float(f[name].quantile(0.99)),
                "current": float(f[name].iloc[-twin.cfg.episode_length:].mean()),
                "cost": var.cost_per_sigma,
            }
            for name, var in twin.variables.items()
            if var.actionable and name in f.columns
        ],
        "scenario": next(s for s in registry.describe() if s["key"] == key),
    })


@app.get("/scenarios")
def scenarios() -> dict:
    return {"scenarios": _jsonable(registry.describe())}


@app.get("/twin/{key}/summary")
def summary(key: str) -> dict:
    return _jsonable(get_twin(key).summary())


@app.get("/twin/{key}/graph")
def graph(key: str) -> dict:
    return _jsonable(get_twin(key).graph_payload())


@app.get("/twin/{key}/graph/score")
def graph_score(key: str) -> dict:
    s = get_twin(key).score_against_truth()
    if s is None:
        raise HTTPException(404, "no ground-truth DAG for this twin")
    return _jsonable(s)


@app.get("/twin/{key}/effects")
def effects(key: str) -> dict:
    """Correlation versus interventional effect for every variable."""
    return {"outcome": get_twin(key).cfg.kpi,
            "rows": _jsonable(get_twin(key).effects())}


@app.get("/twin/{key}/effect/{treatment}")
def effect(key: str, treatment: str) -> dict:
    twin = get_twin(key)
    if treatment not in twin.panel.frame.columns:
        raise HTTPException(404, f"unknown variable '{treatment}'")
    return _jsonable(twin.effect(treatment).to_dict())


@app.get("/twin/{key}/diagnose")
def diagnose(key: str, end: int | None = None) -> dict:
    twin = get_twin(key)
    causes = twin.diagnose(end=end)
    return _jsonable({
        "kpi": twin.cfg.kpi,
        "episode_risk": twin.scm.risk(twin.episode(end)),
        "reference_risk": twin.scm.risk(twin.reference()),
        "narrative": RootCauseAnalyzer.narrative(causes, twin.cfg.kpi),
        "causes": [c.to_dict() for c in causes],
    })


@app.post("/twin/{key}/simulate")
def simulate(key: str, req: InterventionRequest) -> dict:
    twin = get_twin(key)
    unknown = set(req.assignments) - set(twin.panel.frame.columns)
    if unknown:
        raise HTTPException(400, f"unknown variables: {sorted(unknown)}")
    out = twin.simulate_intervention(req.assignments, end=req.end)
    kpi = twin.cfg.kpi
    return _jsonable({
        "assignments": out["assignments"],
        "baseline_risk": out["baseline_risk"],
        "post_risk": out["post_risk"],
        "risk_reduction": out["risk_reduction"],
        "channels": out["channels"],
        "kpi_before": out["before"][kpi].tolist(),
        "kpi_after": out["after"][kpi].tolist(),
    })


def _recommend_worker(key: str, req: RecommendRequest) -> None:
    job = _JOBS[key]
    try:
        twin = get_twin(key)
        twin.cfg.recommend.tolerance = req.tolerance
        twin.cfg.recommend.max_knobs = req.max_knobs
        recs = twin.recommend(top_k=req.top_k, refresh=True)
        job.update(state="done", result=_jsonable({
            "kpi": twin.cfg.kpi,
            "tolerance": req.tolerance,
            "recommendations": [r.to_dict() for r in recs],
            "search_trace": getattr(twin, "recommend_trace", []),
        }))
    except Exception as exc:
        job.update(state="error", message=f"{type(exc).__name__}: {exc}")


@app.post("/twin/{key}/recommend")
def recommend(key: str, req: RecommendRequest) -> dict:
    """Start the intervention search.

    This runs as a job rather than a blocking request. The search
    re-simulates the twin for every candidate, which takes tens of seconds
    here and longer on a modest shared vCPU -- comfortably past the point
    where hosting proxies start dropping connections. Poll
    `/recommend/status` for the result.
    """
    get_twin(key)  # 404 early for an unknown scenario
    with _GLOBAL_LOCK:
        job = _JOBS.get(key)
        if job and job.get("state") == "running":
            return {"state": "running"}
        _JOBS[key] = {"state": "running", "result": None}
    threading.Thread(target=_recommend_worker, args=(key, req),
                     daemon=True).start()
    return {"state": "running"}


@app.get("/twin/{key}/recommend/status")
def recommend_status(key: str) -> dict:
    job = _JOBS.get(key)
    if not job:
        return {"state": "idle"}
    if job["state"] == "done":
        return {"state": "done", **job["result"]}
    if job["state"] == "error":
        return {"state": "error", "message": job.get("message", "failed")}
    return {"state": "running"}


@app.post("/twin/{key}/update")
def update(key: str, req: UpdateRequest) -> dict:
    """Append fresh telemetry and refresh the causal representation."""
    twin = get_twin(key)
    sc = getattr(twin, "scenario", None)
    if sc is None:
        raise HTTPException(400, "twin has no attached generator")
    frame = sc.simulate(n=req.n, seed=req.seed)
    info = twin.update(sc.emit_streams(frame, seed=req.seed),
                       relearn=req.relearn)
    return _jsonable(info)


@app.get("/twin/{key}/series")
def series(key: str, columns: str | None = None, last: int = 600) -> dict:
    twin = get_twin(key)
    f = twin.panel.frame
    cols = [c.strip() for c in columns.split(",")] if columns else list(f.columns)
    missing = set(cols) - set(f.columns)
    if missing:
        raise HTTPException(404, f"unknown columns: {sorted(missing)}")
    sub = f[cols].iloc[-last:]
    return _jsonable({
        "index": [t.isoformat() for t in sub.index],
        "columns": {c: sub[c].tolist() for c in cols},
        "kpi": twin.cfg.kpi,
        "threshold": twin.cfg.failure_threshold,
    })


@app.delete("/twin/{key}")
def reset(key: str) -> dict:
    _TWINS.pop(key, None)
    return {"reset": key}


# The SPA is mounted last so every API route above wins the match first.
_WEB = Path(__file__).resolve().parent.parent / "web"
if _WEB.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEB), html=True), name="web")


def main() -> None:
    import uvicorn
    uvicorn.run("fulcrum.api.main:app", host="127.0.0.1", port=8000,
                reload=False)


if __name__ == "__main__":
    main()
