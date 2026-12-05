# Deploying Fulcrum

The app is a single container: FastAPI serves both the REST API and the
dashboard, so there is nothing else to wire up.

## What it needs

| | |
|---|---|
| memory | ~250 MB with all three twins resident |
| cpu | 1–2 cores; the intervention search is CPU-bound |
| workers | **exactly one** — see below |
| port | `$PORT`, default `7860` |
| disk | ~1 GB image (the scientific stack dominates) |
| network | none at runtime; the dashboard pulls Three.js and GSAP from a CDN on first paint |

**One worker, deliberately.** Fitted twins live in process memory. A second
worker would hold its own cache, so a progress poll could land on a worker
that knows nothing about the build the first one is running, and the UI
would hang at 0%. If you ever need horizontal scale, move the twin cache to
Redis or a shared volume first.

**Twins are baked into the image.** `scripts/prebuild_twins.py` runs during
the Docker build and writes three `.joblib` files (~3.7 MB each). Startup
restores them in about half a second each, so the first visitor gets a
ready dashboard instead of a two-minute progress bar. Without the cache the
app still works — it just builds on demand.

---

## Split: dashboard on Vercel, engine on Render

The dashboard is static files and the engine is a stateful Python service,
so they can be hosted separately. Deploy the backend first — you need its
URL to build the frontend.

### 1. Backend on Render

Render reads `render.yaml`:

1. **New → Blueprint**, point it at this repository, apply.
   Or **New → Web Service → Docker** and accept the defaults.
2. Wait for the build. It takes 8–12 minutes: installing scipy and
   scikit-learn dominates, plus about 4 minutes fitting the twins into
   the image.
3. Confirm it is alive:

   ```bash
   curl https://fulcrum-api.onrender.com/health
   # {"status":"ok","built":["cloud","manufacturing","energy"]}
   ```

Hitting that URL in a browser also serves a fully working dashboard — the
container still ships the frontend, which makes it easy to tell a backend
problem apart from a frontend one.

> **The free plan sleeps after 15 minutes idle.** The first request then
> waits 30–60s for a container to start. The dashboard handles this: it
> polls `/health` before doing anything and shows "Waking the engine…"
> with a running count. Upgrade to a paid instance to remove the wait.

### 2. Frontend on Vercel

1. **Add New → Project**, import this repository.
2. Leave the framework preset as **Other**. `vercel.json` already sets the
   build command and output directory.
3. Add an environment variable:

   | name | value |
   |---|---|
   | `FULCRUM_API_BASE` | `https://fulcrum-api.onrender.com` |

   Set it for Production, Preview and Development.
4. Deploy.

The build runs `scripts/build_web_config.js`, which writes
`fulcrum/web/config.js` with that URL. Everything else is copied as-is.

**If you forget the variable** the build still succeeds but the dashboard
calls its own origin and every API request 404s. The build log prints a
warning; the fix is to set the variable and redeploy.

### 3. Lock down CORS (optional)

The engine allows any origin by default, which is fine for a public
read-only demo. To restrict it, set on Render:

```
FULCRUM_CORS_ORIGINS = https://your-app.vercel.app
```

Comma-separate multiple origins. Remember Vercel preview deployments get
their own hostnames, so a wildcard is often more practical.

---

## Hugging Face Spaces

1. Create a Space: **New Space → SDK: Docker → Blank**. CPU basic (free,
   2 vCPU / 16 GB) is plenty.

2. Push this repository to it:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space main
   ```

   Or clone the Space and copy the files in. The Space needs, at minimum:
   `Dockerfile`, `requirements.txt`, `fulcrum/`, `scripts/`,
   `pyproject.toml`, `README.md`.

3. The YAML front-matter at the top of `README.md` is what configures the
   Space — in particular `sdk: docker` and `app_port: 7860`. Keep it.

The first build takes roughly 8–12 minutes: most of it is installing
scipy/scikit-learn, plus about 4 minutes pre-building the twins. Subsequent
builds reuse the dependency layer and are much faster.

### Verifying

```bash
curl https://<user>-<space-name>.hf.space/health
```

```json
{"status":"ok","scenarios":["cloud","manufacturing","energy"],"built":["cloud","manufacturing","energy"]}
```

`built` listing all three means the baked cache was restored and the
dashboard will load instantly.

---

## Anywhere else

The image is a plain container with no Hugging Face specifics.

```bash
docker build -t fulcrum .
docker run -p 8000:8000 -e PORT=8000 fulcrum
```

**Render** — New → Web Service → Docker. Set health check path to
`/health`. The free tier (512 MB) fits but sleeps after 15 minutes idle,
and waking takes ~30 s.

**Cloud Run** — needs two non-default settings, or the intervention search
will be cut off and every visitor will pay a cold start:

```bash
gcloud run deploy fulcrum --source . \
  --memory 1Gi --cpu 2 --timeout 120 \
  --min-instances 1 --max-instances 1 --port 8080
```

`--max-instances 1` matters for the same reason as single-worker: twin
state is per-instance.

---

## Configuration

| variable | where | default | purpose |
|---|---|---|---|
| `PORT` | backend | `7860` | listen port |
| `FULCRUM_CACHE_DIR` | backend | `.cache` | where fitted twins are read and written |
| `FULCRUM_PRELOAD` | backend | `1` | restore cached twins at startup; `0` to defer |
| `FULCRUM_N` | backend | `3000` | samples of history per twin |
| `FULCRUM_SEED` | backend | `1` | generator seed |
| `FULCRUM_CORS_ORIGINS` | backend | `*` | comma-separated allowed origins |
| `FULCRUM_API_BASE` | **frontend** | *(empty)* | absolute URL of the engine; empty means same-origin |

`FULCRUM_N` and `FULCRUM_SEED` are part of the cache key, so changing
either invalidates the baked twins and forces a rebuild on first use.

## Rebuilding the cache

```bash
python scripts/prebuild_twins.py                 # all scenarios
python scripts/prebuild_twins.py cloud --force   # just one, ignore existing
```
