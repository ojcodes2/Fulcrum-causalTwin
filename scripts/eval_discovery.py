"""Grade causal discovery against each scenario's known DAG."""

from __future__ import annotations

import argparse
import time

import pandas as pd

from fulcrum.discovery import CausalDiscovery, DiscoveryConfig, score_graph
from fulcrum.ingest import IngestConfig, Ingestor
from fulcrum.scenarios import registry

pd.set_option("display.width", 220)


def run(key: str, n: int, boot: int, seed: int, verbose: bool) -> dict:
    s = registry.get(key)
    frame = s.simulate(n=n, seed=seed)
    panel = Ingestor(s.variables, IngestConfig(freq_seconds=s.sample_seconds)).run(
        s.emit_streams(frame, seed=seed)
    )
    disc = CausalDiscovery(DiscoveryConfig(n_bootstrap=boot, random_state=seed),
                           knowledge=s.prior)
    t0 = time.time()
    G = disc.fit(panel)
    elapsed = time.time() - t0

    sc = score_graph(G, s.true_edges(), list(G.nodes))
    sc["scenario"] = key
    sc["seconds"] = round(elapsed, 1)
    sc["per_method"] = disc.report_["method_edge_counts"]

    if verbose:
        print(f"\n--- {key} ({elapsed:.1f}s) ---")
        print("  per-method raw edges:", disc.report_["method_edge_counts"])
        print("  differenced:", disc.report_["differenced"])
        print("  MISSING :", sc["missing"])
        print("  SPURIOUS:", sc["spurious"])
    return sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="*", default=None)
    ap.add_argument("-n", type=int, default=2500)
    ap.add_argument("--boot", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    keys = args.scenarios or registry.available()
    rows = [run(k, args.n, args.boot, args.seed, args.verbose) for k in keys]

    cols = ["scenario", "n_true_edges", "n_pred_edges", "true_positives",
            "false_positives", "false_negatives", "reversed", "precision",
            "recall", "f1", "shd", "skeleton_f1", "seconds"]
    print("\n" + pd.DataFrame(rows)[cols].to_string(index=False))
    print(f"\nmean F1 = {pd.DataFrame(rows)['f1'].mean():.3f}   "
          f"mean SHD = {pd.DataFrame(rows)['shd'].mean():.1f}")


if __name__ == "__main__":
    main()
