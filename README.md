---
title: Fulcrum
emoji: 🔧
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Causal digital twin that finds why a system fails and the smallest fix
---

# Fulcrum

**A causal digital twin that explains *why* a system is failing — and finds the smallest change that fixes it.**

> The block above is Hugging Face Space configuration. See [DEPLOY.md](DEPLOY.md).

Conventional monitoring is good at predicting *what* will happen and bad at explaining *why*. It cannot tell the difference between:

> “Sensor X is correlated with the failure”

and

> “Changing Sensor X would actually prevent the failure.”

Fulcrum draws that distinction explicitly, for every variable, with a number attached. The name is the thesis: find the point of leverage where the smallest push moves the whole system.

Here is the headline result from the bundled cloud system. `node_cpu_pct` is the most intuitive thing to scale, and it is **causally inert**:

| variable | correlation with KPI | effect of `do(X)` | verdict |
|---|---|---|---|
| `gc_pause_ms` | +0.95 | **+0.79** | GENUINE — a real driver |
| `heap_used_pct` | +0.75 | **+0.55** | GENUINE — the actual root cause |
| `node_cpu_pct` | +0.50 | **0.00** | **SPURIOUS** — scaling CPU does nothing |
| `slow_query_rate` | +0.35 | **0.00** | **INERT** — no causal path to the KPI |
| `cache_hit_ratio` | −0.21 | **+0.08** | **SIGN FLIP** — acting on the correlation backfires |
| `thread_queue_depth` | +0.94 | — | **WEAK OVERLAP** — not credibly estimable |

During an incident it separates cause from consequence:

| variable | deviation | structural residual | verdict |
|---|---|---|---|
| `gc_pause_ms` | **+28.1σ** | +0.44σ | symptom — behaving exactly as its inputs dictate |
| `heap_used_pct` | +10.1σ | **+8.03σ** | **ROOT CAUSE** — violating its own equation |
| `slow_query_rate` | +5.5σ | **+3.37σ** | **ROOT CAUSE** — second, independent fault |

`gc_pause_ms` is the loudest signal in the room, and it is not the problem. Both injected faults are recovered from data alone, on a graph the system discovered for itself.

Then it proposes the fix, and the fix makes physical sense for a memory leak:

> **Increase `heap_limit_mb` to 3290 MB and `db_pool_size` to 36.5 conns** — simulated failure rate falls from **56% → 10%**. 2 knobs, 2.29σ of movement, target met.

On the battery system it finds a one-knob fix worth 0.6σ of effort: **raise fan duty to 33.7%, risk 92% → 5%** — even though fan speed is *negatively* correlated with the outcome, because fans only spin up once things are already hot.

---

## Quick start

```bash
pip install -e .                 # core
pip install causal-learn lingam  # optional extra discovery methods

fulcrum ui                       # dashboard + API on http://127.0.0.1:8000
fulcrum scenarios                # list the bundled systems
fulcrum analyze cloud            # full pipeline, headless
fulcrum serve                    # API only
```

`fulcrum ui` serves the web dashboard and the REST API from one process and opens a browser. The 3D graph needs WebGL and loads Three.js and GSAP from a CDN, so the dashboard wants a network connection on first paint; the engine itself is fully offline.

```bash
python scripts/demo.py cloud          # narrated end-to-end walkthrough
python scripts/eval_discovery.py      # score discovery against known DAGs
python scripts/prebuild_twins.py      # fit + cache all twins (~4 min)
pytest -m "not slow"                  # fast suite
pytest -m slow                        # end-to-end suite
```

## Deploy

```bash
docker build -t fulcrum .
docker run -p 7860:7860 fulcrum
```

The twins are fitted during the image build and restored at startup in
about half a second each, so the container serves a ready dashboard rather
than making the first visitor wait two minutes. Run it with **one worker** —
fitted twins live in process memory.

Full instructions for Hugging Face Spaces, Render and Cloud Run are in
[DEPLOY.md](DEPLOY.md).

---

## How it works

```
heterogeneous feeds → aligned panel → causal discovery → SCM
                                             ↓            ↓
                              identification ←─────→ counterfactuals
                                      ↓                   ↓
                         correlation vs causation   root cause + minimal fix
```

### 1. Ingestion
Multi-rate sensors with dropouts, append-only event logs and categorical mode strings are folded onto one clock. Events become both an impulse and an exponential **recency** feature, because a deploy four minutes ago is still causally live even though the impulse is zero. A drift monitor tracks when channels move.

### 2. Causal discovery
Four methods with complementary blind spots, fused by **noisy-OR** with stability selection across block-bootstrap resamples:

| method | what it contributes | where it fails |
|---|---|---|
| **Sparse parent regression** | order-constrained parent selection by unique variance explained | needs a partial order |
| **PC** | conditional-independence structure | weak on dense, collinear graphs |
| **DirectLiNGAM** | orients edges PC must leave ambiguous | needs non-Gaussian noise |
| **Granger** | lagged effects, uses the arrow of time | blind to contemporaneous links |

Each runs on the view of the data that suits it — rank-transformed for PC, raw for LiNGAM (which *needs* the non-Gaussianity that ranking destroys), and both plus a healthy-operation window for the regression methods.

Scored against each generator's known DAG:

| system | precision | recall | F1 | faults localised |
|---|---|---|---|---|
| cloud | 0.67 | 0.89 | **0.77** | 2 / 2 |
| manufacturing | 0.64 | 0.56 | 0.60 | 2 / 2 |
| energy | 0.62 | 0.67 | 0.65 | 2 / 3 |

Six of seven injected faults are localised, with no false positives, on graphs the system learned itself. Discovery improved from F1 0.25 to 0.67 during development; the biggest single gain came from giving each method the *view of the data it needs*.

Domain knowledge enters as a declared `KnowledgeBase` (tiers, forbidden edges, roots/sinks). It is a real constraint, not the answer: the priors still admit **4–5× more candidate edges than actually exist**.

### 3. Separating correlation from causation
For each variable the engine finds a **back-door adjustment set** by d-separation, then estimates `E[Y | do(X = x+σ)] − E[Y | do(X = x)]` by g-computation, averaging the fitted response over the real covariate distribution.

Three guards stop it reporting confident nonsense:
- **Positivity check** — if a variable is >93% explained by its own adjustment set, there is no natural experiment left in the data and the tool declines to claim an effect.
- **CI straddles zero** → reported as UNCERTAIN rather than a direction.
- **Refutation suite** — placebo treatment, random common cause, subset stability.

A variable with no causal path gets an effect of **exactly 0.0** — an identification success, not a failure.

### 4. Root cause
Three signals, because each is wrong alone:

1. **Deviation** — how abnormal it looks. Nearly useless: everything downstream of a fault looks abnormal.
2. **Structural residual** — how far it sits from what *its own parents* predict. This is the localiser. A victim is perfectly consistent with its inputs; the broken component violates its own equation.
3. **Counterfactual necessity and sufficiency** — would the failure have been avoided had this stayed nominal, and is this alone enough to cause it?

### 5. Smallest effective intervention
A constrained search, not a ranking:

```
minimise (number of knobs, total movement, operational cost)
subject to  risk(do(knobs)) ≤ tolerance
```

Only actionable variables with a causal path to the KPI are eligible — clamping p99 latency would "fix" every incident and is not something anyone can do. Every candidate is scored by **re-simulating the twin** under `do()`, so saturation and side effects fall out of the simulation rather than a linear extrapolation.

---

## The three systems

| key | domain | KPI | injected faults |
|---|---|---|---|
| `cloud` | microservice platform | SLO error-budget burn | heap leak, query regression |
| `manufacturing` | CNC machining cell | scrap rate | bearing spalling, coolant fouling |
| `energy` | grid-scale battery | thermal runaway risk | pump wear, cell imbalance, chiller loss |

Each ships a known ground-truth DAG, so every claim above is measured rather than asserted. Each also contains a deliberate **decoy**: a sensor that is among the most correlated signals on the asset and causes nothing.

Adding a system means adding one `Scenario` to `fulcrum/scenarios/registry.py`; it then appears in the CLI, API and dashboard automatically.

---

## API

| endpoint | purpose |
|---|---|
| `GET /scenarios` | available systems |
| `POST /twin/{key}/build` · `GET /twin/{key}/status` | async build with progress |
| `GET /twin/{key}/bundle` | everything the dashboard needs, one round trip |
| `GET /twin/{key}/graph` | discovered causal graph |
| `GET /twin/{key}/effects` | correlation vs. interventional effect |
| `GET /twin/{key}/diagnose` | ranked root causes + narrative |
| `POST /twin/{key}/simulate` | explicit `do(X := v)` what-if |
| `POST /twin/{key}/recommend` | smallest effective intervention |
| `POST /twin/{key}/update` | stream new data, refresh the twin |

Interactive docs at `/docs`.

---

## Honest limitations

- **No latent-confounder handling.** Back-door adjustment assumes causal sufficiency. A hidden common cause biases the estimates; FCI/ADMG support would be the right extension.
- **Discovery is imperfect** (F1 0.60–0.77) and errors propagate. A missing edge can make a true cause look inert. The dashboard shows the scorecard so you can see this rather than trusting the graph blindly.
- **Feedback loops** are only representable through lags; the contemporaneous subgraph must be acyclic.
- **Interventions are clipped to observed support.** The twin will not extrapolate to settings the data never visited, which means it can decline to answer.
- **Near-deterministic relationships are not identifiable** from observation at all. The tool detects this and says so rather than guessing.
- The bundled systems are **synthetic**. They are built to be hard in the specific ways real plants are hard — confounding, mediation, decoys, multi-rate sensing, accumulating state — but they are not a substitute for a real deployment.

## Layout

```
fulcrum/
  scenarios/   three pluggable ground-truth systems
  ingest/      multi-rate alignment, event encoding, drift
  discovery/   four methods + noisy-OR ensemble + scoring
  scm/         structural model, batched rollouts, counterfactuals
  identify/    back-door sets, g-computation, positivity, refutation
  explain/     root-cause attribution
  recommend/   minimal-intervention search
  engine.py    orchestration and continuous update
  api/         FastAPI service
  web/         dashboard (Three.js causal graph, GSAP motion)
  ui/          legacy Streamlit dashboard (`fulcrum streamlit`)
```
