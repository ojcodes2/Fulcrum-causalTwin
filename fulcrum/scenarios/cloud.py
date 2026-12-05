"""Cloud microservice twin.

The structure is chosen so that naive correlation is actively misleading:

* `node_cpu_pct` is a pure descendant of traffic and GC. It tracks latency
  almost perfectly and causes nothing. Buying bigger CPUs changes nothing.
* `replica_count` and `db_pool_size` are set by an autoscaler reacting to
  traffic. Observationally, *more* replicas go with *worse* latency, because
  they only appear when the system is already under load. Intervening to add
  replicas genuinely helps. The correlation and the causal effect have
  opposite signs, which is the whole point of the project.
"""

from __future__ import annotations

import numpy as np

from fulcrum.core.types import KnowledgeBase, VarKind, Variable
from fulcrum.scenarios.base import Fault, NodeSpec, Scenario

DAY = 2880  # samples per day at 30 s cadence


def _v(name, kind, unit, desc, bounds=None, nominal=None,
       actionable=False, cost=1.0, lag=1):
    return Variable(name=name, kind=kind, unit=unit, description=desc,
                    bounds=bounds, nominal=nominal, actionable=actionable,
                    cost_per_sigma=cost, typical_lag=lag)


VARIABLES = {
    # Customer demand is observed, not chosen. Load is shed through
    # rate_limit_pct, which is the knob an operator actually has.
    "rps_offered": _v("rps_offered", VarKind.EXOGENOUS, "req/s",
                      "Offered request load reaching the edge", (200, 9000),
                      (1200, 3200)),
    "deploy": _v("deploy", VarKind.EVENT, "flag",
                 "Code deployment / rollout event", (0, 1), (0, 0),
                 actionable=True, cost=4.0),
    "replica_count": _v("replica_count", VarKind.ACTUATOR, "pods",
                        "Service replicas (autoscaler-managed)", (3, 40),
                        (8, 16), actionable=True, cost=1.4),
    "cache_size_mb": _v("cache_size_mb", VarKind.ACTUATOR, "MB",
                        "Edge cache allocation", (128, 4096), (384, 1024),
                        actionable=True, cost=1.0),
    "db_pool_size": _v("db_pool_size", VarKind.ACTUATOR, "conns",
                       "Database connection pool size", (10, 200), (30, 70),
                       actionable=True, cost=0.8),
    "heap_limit_mb": _v("heap_limit_mb", VarKind.ACTUATOR, "MB",
                        "JVM max heap per pod", (512, 8192), (1536, 3072),
                        actionable=True, cost=1.6),
    "rate_limit_pct": _v("rate_limit_pct", VarKind.ACTUATOR, "%",
                         "Share of traffic shed by admission control",
                         (0, 45), (0, 12), actionable=True, cost=5.0),
    "rps_per_node": _v("rps_per_node", VarKind.SENSOR, "req/s",
                       "Load per replica", (0, 2000), (80, 260)),
    "cache_hit_ratio": _v("cache_hit_ratio", VarKind.SENSOR, "ratio",
                          "Edge cache hit ratio", (0.0, 1.0), (0.55, 0.85)),
    "db_qps": _v("db_qps", VarKind.SENSOR, "q/s",
                 "Queries reaching the database", (0, 3000), (60, 260)),
    "slow_query_rate": _v("slow_query_rate", VarKind.SENSOR, "q/s",
                          "Queries exceeding 100 ms", (0, 60), (0.2, 2.5)),
    "db_conn_wait_ms": _v("db_conn_wait_ms", VarKind.SENSOR, "ms",
                          "Time blocked waiting for a pooled connection",
                          (0, 4000), (0, 20)),
    "db_cpu_pct": _v("db_cpu_pct", VarKind.SENSOR, "%",
                     "Database CPU utilisation", (0, 100), (15, 55)),
    "heap_used_pct": _v("heap_used_pct", VarKind.SENSOR, "%",
                        "Heap occupancy after last collection", (0, 100),
                        (20, 60)),
    "gc_pause_ms": _v("gc_pause_ms", VarKind.SENSOR, "ms",
                      "Stop-the-world GC pause", (0, 4000), (0, 20)),
    "node_cpu_pct": _v("node_cpu_pct", VarKind.SENSOR, "%",
                       "Application node CPU utilisation", (0, 100), (20, 60)),
    "thread_queue_depth": _v("thread_queue_depth", VarKind.SENSOR, "tasks",
                             "Worker pool backlog", (0, 500), (0, 8)),
    "p99_latency_ms": _v("p99_latency_ms", VarKind.SENSOR, "ms",
                         "p99 end-to-end request latency", (0, 20000), (20, 120)),
    "error_rate_pct": _v("error_rate_pct", VarKind.SENSOR, "%",
                         "5xx responses", (0, 100), (0, 0.5)),
    "slo_burn_rate": _v("slo_burn_rate", VarKind.KPI, "x",
                        "Error-budget burn rate (>1.0 breaches the SLO)",
                        (0, 50), (0, 0.6)),
}


def _nodes() -> dict[str, NodeSpec]:
    n: dict[str, NodeSpec] = {}

    def add(name, parents, fn, noise=1.0, kind="gauss", init=0.0, clip=None):
        n[name] = NodeSpec(name, parents, fn, noise, kind, init, clip)

    add("rps_offered", {},
        lambda p, e, t, prev: (
            2100
            + 760 * np.sin(2 * np.pi * t / DAY)
            + 240 * np.sin(2 * np.pi * t / (DAY / 8) + 1.1)
            + 150 * e
        ),
        noise=1.0, clip=(150, 9000), init=2100)

    # Deploys arrive as rare Poisson-ish shocks.
    add("deploy", {}, lambda p, e, t, prev: float(e > 2.75), noise=1.0, clip=(0, 1))

    # Autoscaler: reacts to traffic with a delay. This is what confounds
    # replica_count with every downstream symptom.
    add("replica_count", {"rps_offered": 2},
        lambda p, e, t, prev: np.round(4.0 + p["rps_offered"] / 290.0 + 0.9 * e),
        noise=1.0, clip=(3, 40), init=11)

    # Config knobs drift under change management but mean-revert to a
    # standard. Modelled as Ornstein-Uhlenbeck so they stay stationary
    # instead of wandering into their clips.
    add("cache_size_mb", {},
        lambda p, e, t, prev: (
            (prev if prev > 0 else 700.0) + 0.05 * (700.0 - (prev if prev > 0 else 700.0))
            + 90.0 * e
        ),
        noise=1.0, kind="laplace", clip=(160, 4096), init=700)

    # Capacity planning also tracks traffic -> same confounding trap.
    add("db_pool_size", {"rps_offered": 3},
        lambda p, e, t, prev: np.round(18.0 + p["rps_offered"] / 115.0 + 3.0 * e),
        noise=1.0, clip=(10, 200), init=38)

    add("heap_limit_mb", {},
        lambda p, e, t, prev: (
            (prev if prev > 0 else 2048.0) + 0.05 * (2048.0 - (prev if prev > 0 else 2048.0))
            + 165.0 * e
        ),
        noise=1.0, kind="laplace", clip=(640, 8192), init=2048)

    # Telemetry is sampled and aggregated, so every measured channel below
    # carries genuine observation noise on top of the physics. Without it
    # these nodes would be deterministic functions of their parents, which
    # silently breaks the faithfulness assumption that constraint-based
    # discovery depends on.
    # Admission control tightens as traffic rises. This is the sign-flip
    # trap: the limiter is only turned up during busy, unhealthy periods, so
    # it *correlates* with bad latency while actually relieving it.
    add("rate_limit_pct", {"rps_offered": 1},
        lambda p, e, t, prev: -8.0 + 0.0080 * p["rps_offered"] + 1.3 * e,
        noise=1.0, clip=(0, 45), init=9)

    # Admitted traffic is folded straight into per-node load rather than
    # modelled as its own channel: a request counter is a deterministic
    # function of offered load and the limiter, and carrying it as a
    # separate node would plant an unidentifiable relationship in the
    # middle of the graph.
    add("rps_per_node",
        {"rps_offered": 0, "rate_limit_pct": 0, "replica_count": 0},
        lambda p, e, t, prev: (
            # Real load balancing is never perfectly even: hot shards,
            # sticky sessions and pod churn give per-node load genuine
            # variation of its own. Without it this channel would be a
            # deterministic function of three other candidate variables
            # and no effect on it could be identified.
            p["rps_offered"] * (1.0 - p["rate_limit_pct"] / 100.0)
            / max(p["replica_count"], 1.0) + 22.0 * e
        ),
        noise=1.0, clip=(1, 2000), init=190)

    add("cache_hit_ratio", {"cache_size_mb": 0, "deploy": 0},
        lambda p, e, t, prev: (
            0.52 + 0.155 * np.log(max(p["cache_size_mb"], 64) / 256.0)
            - 0.34 * p["deploy"] + 0.02 * e
        ),
        noise=1.0, clip=(0.03, 0.985), init=0.65)

    add("db_qps", {"rps_per_node": 0, "cache_hit_ratio": 0, "replica_count": 0},
        lambda p, e, t, prev: (
            p["rps_per_node"] * max(p["replica_count"], 1.0)
            * (1.0 - p["cache_hit_ratio"]) * 0.235 + 12.0 * e
        ),
        noise=1.0, clip=(1, 3000), init=165)

    add("slow_query_rate", {"deploy": 1, "db_qps": 0},
        lambda p, e, t, prev: 0.25 + 2.6 * p["deploy"] + 0.0042 * p["db_qps"] + 0.12 * e,
        noise=1.0, kind="gamma", clip=(0, 60), init=0.9)

    # Slow queries hold pooled connections open, so they amplify queueing
    # on top of raw volume.
    add("db_conn_wait_ms", {"db_qps": 0, "db_pool_size": 0, "slow_query_rate": 0},
        lambda p, e, t, prev: (
            0.85 * (p["db_qps"] / max(p["db_pool_size"], 1.0)) ** 1.65
            * (1.0 + 0.34 * p["slow_query_rate"]) * (1.0 + 0.16 * e) + 0.8 * e
        ),
        noise=1.0, clip=(0, 4000), init=8.0)

    add("db_cpu_pct", {"db_qps": 0, "slow_query_rate": 0},
        lambda p, e, t, prev: 11.0 + 0.082 * p["db_qps"] + 4.4 * p["slow_query_rate"] + 1.4 * e,
        noise=1.0, clip=(0, 100), init=30)

    # Memory leak faults land here as a ramping offset.
    add("heap_used_pct", {"rps_per_node": 0, "heap_limit_mb": 0},
        lambda p, e, t, prev: (
            100.0 * (290.0 + 1.15 * p["rps_per_node"]) / max(p["heap_limit_mb"], 256.0)
            + 1.1 * e
        ),
        noise=1.0, clip=(3, 99.5), init=26)

    add("gc_pause_ms", {"heap_used_pct": 0, "heap_limit_mb": 0},
        lambda p, e, t, prev: (
            (2.0 + 185.0 * (p["heap_used_pct"] / 100.0) ** 8
             + 0.0035 * p["heap_limit_mb"]) * (1.0 + 0.15 * e) + 1.1 * e
        ),
        noise=1.0, kind="gamma", clip=(0, 4000), init=9)

    # Decoy: tracks everything, influences nothing.
    add("node_cpu_pct", {"rps_per_node": 0, "gc_pause_ms": 0},
        lambda p, e, t, prev: 14.0 + 0.092 * p["rps_per_node"] + 0.115 * p["gc_pause_ms"] + 2.1 * e,
        noise=1.0, clip=(0, 100), init=33)

    add("thread_queue_depth",
        {"db_conn_wait_ms": 0, "gc_pause_ms": 0, "rps_per_node": 0},
        lambda p, e, t, prev: (
            0.4 + 0.062 * p["db_conn_wait_ms"] + 0.052 * p["gc_pause_ms"]
            + 0.013 * p["rps_per_node"] + 0.35 * e
        ),
        noise=1.0, kind="gamma", clip=(0, 500), init=3.4)

    add("p99_latency_ms",
        {"thread_queue_depth": 0, "db_conn_wait_ms": 0,
         "gc_pause_ms": 0, "db_cpu_pct": 0},
        lambda p, e, t, prev: (
            (22.0 + 1.85 * p["thread_queue_depth"] + 0.55 * p["db_conn_wait_ms"]
             + 1.30 * p["gc_pause_ms"] + 0.40 * p["db_cpu_pct"])
            * (1.0 + 0.09 * e) + 4.0 * e
        ),
        noise=1.0, clip=(1, 20000), init=52)

    add("error_rate_pct", {"p99_latency_ms": 0, "thread_queue_depth": 0},
        lambda p, e, t, prev: (
            (0.04 + 0.0052 * max(p["p99_latency_ms"] - 170.0, 0.0)
             + 0.030 * p["thread_queue_depth"]) * (1.0 + 0.13 * e) + 0.030 * abs(e)
        ),
        noise=1.0, clip=(0, 100), init=0.15)

    add("slo_burn_rate", {"error_rate_pct": 0, "p99_latency_ms": 0},
        lambda p, e, t, prev: (
            (0.34 * p["error_rate_pct"] + 0.0055 * p["p99_latency_ms"])
            * (1.0 + 0.08 * e) + 0.02 * e
        ),
        noise=1.0, clip=(0, 50), init=0.33)

    return n


PRIOR = KnowledgeBase(
    roots=["rps_offered", "deploy", "cache_size_mb", "heap_limit_mb"],
    sinks=["slo_burn_rate"],
    forbidden_edges=[
        ("p99_latency_ms", "rps_offered"),
        ("error_rate_pct", "rps_offered"),
        ("slo_burn_rate", "p99_latency_ms"),
        ("gc_pause_ms", "heap_limit_mb"),
        ("db_cpu_pct", "db_pool_size"),
        ("node_cpu_pct", "p99_latency_ms"),
        ("node_cpu_pct", "thread_queue_depth"),
    ],
    required_edges=[
        ("p99_latency_ms", "error_rate_pct"),
        ("error_rate_pct", "slo_burn_rate"),
    ],
    tiers={
        "rps_offered": 0, "deploy": 0, "cache_size_mb": 0, "heap_limit_mb": 0,
        "rate_limit_pct": 1, "replica_count": 1, "db_pool_size": 1,
        "rps_per_node": 3, "cache_hit_ratio": 3,
        "db_qps": 4, "heap_used_pct": 4,
        "slow_query_rate": 5, "db_conn_wait_ms": 5, "gc_pause_ms": 5,
        "db_cpu_pct": 6, "node_cpu_pct": 6,
        "thread_queue_depth": 7,
        "p99_latency_ms": 8,
        "error_rate_pct": 9,
        "slo_burn_rate": 10,
    },
)

FAULTS = [
    Fault(name="heap_leak", target="heap_used_pct", start=1500, ramp=900,
          magnitude=66.0, mode="offset",
          description="Connection objects retained after a rollout; heap "
                      "occupancy climbs until GC pauses dominate latency."),
    # Deliberately well separated from the heap leak. Two slow ramps that
    # begin together are close to indistinguishable: either can stand in
    # for the other, and the attribution splits arbitrarily between them.
    Fault(name="query_regression", target="slow_query_rate", start=780,
          ramp=180, magnitude=2.2, mode="offset",
          description="A dropped index makes a hot query table-scan; onset "
                      "is abrupt and well before the heap leak."),
]

SCENARIO = Scenario(
    key="cloud",
    title="Cloud Microservice Platform",
    domain="Cloud infrastructure",
    description=(
        "A latency-sensitive API backed by a connection-pooled database, an "
        "edge cache and a JVM runtime, fronted by an autoscaler. Two latent "
        "faults are injected: a heap leak and a query regression."
    ),
    variables=VARIABLES,
    nodes=_nodes(),
    kpi="slo_burn_rate",
    failure_threshold=1.0,
    failure_direction="above",
    sample_seconds=30.0,
    slow_channels={"db_cpu_pct": 4, "cache_hit_ratio": 2, "heap_used_pct": 2},
    event_channels=["deploy"],
    categorical_channels={"node_cpu_pct": ["idle", "normal", "busy", "saturated"]},
    faults=FAULTS,
    prior=PRIOR,
    narrative={
        "decoy": "node_cpu_pct",
        "sign_flip": "rate_limit_pct",
        "true_root": "heap_used_pct",
        "story": (
            "Operators page on p99 latency. CPU dashboards light up, so the "
            "instinct is to scale out or buy bigger nodes. CPU is a symptom; "
            "the heap leak driving GC pauses is the cause."
        ),
    },
)
