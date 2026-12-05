"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")


def _default_port(fallback: int) -> int:
    """Hosting platforms hand the port over in $PORT."""
    try:
        return int(os.environ.get("PORT", fallback))
    except ValueError:
        return fallback


def _serve(args: argparse.Namespace) -> int:
    import uvicorn
    # One worker: fitted twins are held in process memory, so a second
    # worker would answer progress polls for builds it cannot see.
    uvicorn.run("fulcrum.api.main:app", host=args.host, port=args.port,
                reload=args.reload, workers=1)
    return 0


def _ui(args: argparse.Namespace) -> int:
    """Serve the web dashboard (API + SPA on one port)."""
    import threading
    import webbrowser

    import uvicorn
    url = f"http://127.0.0.1:{args.port}"
    print(f"\n  Fulcrum dashboard  ->  {url}")
    print(f"  API reference         ->  {url}/docs\n")
    if not args.no_browser:
        threading.Timer(1.6, lambda: webbrowser.open(url)).start()
    uvicorn.run("fulcrum.api.main:app", host=args.host, port=args.port,
                log_level="warning")
    return 0


def _streamlit(args: argparse.Namespace) -> int:
    """Legacy Streamlit dashboard, kept as a fallback."""
    import subprocess
    from pathlib import Path
    app = Path(__file__).parent / "ui" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app),
                            "--server.port", str(args.port)])


def _list(args: argparse.Namespace) -> int:
    from fulcrum.scenarios import registry
    for s in registry.describe():
        print(f"\n{s['key']:<15} {s['title']}  [{s['domain']}]")
        print(f"  {s['description']}")
        print(f"  KPI {s['kpi']} {s['direction']} {s['threshold']} | "
              f"{s['n_variables']} variables | {s['n_true_edges']} true edges")
        print(f"  actionable: {', '.join(s['actionable'])}")
    return 0


def _analyze(args: argparse.Namespace) -> int:
    from fulcrum.engine import CausalTwin, EngineConfig
    from fulcrum.explain import RootCauseAnalyzer
    from fulcrum.recommend import InterventionRecommender

    cfg = EngineConfig()
    cfg.recommend.tolerance = args.tolerance
    twin = CausalTwin.from_scenario(args.scenario, n=args.n, seed=args.seed,
                                    config=cfg)
    twin.fit()

    out = {
        "summary": twin.summary(),
        "effects": twin.effects().to_dict("records"),
        "root_causes": [c.to_dict() for c in twin.diagnose()],
        "recommendations": [r.to_dict() for r in twin.recommend()],
    }
    out["narrative"] = RootCauseAnalyzer.narrative(twin.diagnose(), twin.cfg.kpi)

    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        pd.set_option("display.width", 200)
        print(f"\n=== {args.scenario} ===")
        print(f"risk now: {twin.risk_now():.1%}")
        print("\n-- correlation vs causation --")
        print(twin.effects()[["variable", "correlation", "ate_per_sigma",
                              "verdict"]].head(10).to_string(index=False))
        print("\n-- root cause --")
        print(out["narrative"])
        print("\n-- recommendation --")
        recs = twin.recommend()
        if recs:
            print(InterventionRecommender.to_frame(recs).to_string(index=False))
        else:
            print("no actionable intervention found")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="fulcrum",
        description="Causal digital twin: discover why a system is failing "
                    "and the smallest intervention that fixes it.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="run the FastAPI service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=_default_port(8000))
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=_serve)

    u = sub.add_parser("ui", help="run the web dashboard (recommended)")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=_default_port(8000))
    u.add_argument("--no-browser", action="store_true")
    u.set_defaults(func=_ui)

    sl = sub.add_parser("streamlit", help="legacy Streamlit dashboard")
    sl.add_argument("--port", type=int, default=8501)
    sl.set_defaults(func=_streamlit)

    ls = sub.add_parser("scenarios", help="list the bundled systems")
    ls.set_defaults(func=_list)

    a = sub.add_parser("analyze", help="run the full pipeline headlessly")
    a.add_argument("scenario")
    a.add_argument("-n", type=int, default=3000)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--tolerance", type=float, default=0.10)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=_analyze)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
