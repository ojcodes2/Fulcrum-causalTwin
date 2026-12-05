/* Application controller: data loading, view routing, GSAP motion. */

import { CausalGraph3D } from './graph3d.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const gsap = () => window.gsap;

const STAGES = [
  'Aligning heterogeneous feeds',
  'Discovering causal structure',
  'Fitting structural equations',
  'Separating correlation from causation',
  'Attributing root cause',
];

const state = {
  key: null,
  bundle: null,
  graph3d: null,
  knobs: {},
  view: 'overview',
};

const pct = (v) => `${(v * 100).toFixed(1)}%`;
const sgn = (v, d = 3) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
const esc = (s) => String(s).replace(/[&<>"]/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* ───────────────────────── boot ───────────────────────── */

async function boot() {
  const stepsEl = $('#loader-steps');
  stepsEl.innerHTML = STAGES
    .map((s, i) => `<div class="loader-step" data-i="${i}">${s}</div>`).join('');

  // The engine may be asleep on a free tier; wait for it before anything
  // else, and say so rather than showing a dead dashboard.
  try {
    await API.wake((secs) => {
      $('#loader-stage').textContent = secs < 4
        ? 'Reaching the engine…'
        : `Waking the engine… ${secs}s (free tier cold start, up to a minute)`;
    });
  } catch (e) {
    $('#loader-stage').innerHTML =
      `<span style="color:var(--ember)">${esc(e.message)}</span>`;
    const sub = $('#loader-sub');
    if (sub) {
      sub.textContent = API.base
        ? `Engine expected at ${API.base}. Check it is running and that CORS allows this origin.`
        : 'Check the server is running, then reload.';
    }
    return;
  }

  let scenarios;
  try {
    scenarios = (await API.scenarios()).scenarios;
  } catch (e) {
    $('#loader-stage').textContent = `Cannot reach the API: ${e.message}`;
    return;
  }

  $('#scenario-switch').innerHTML = scenarios
    .map((s, i) => `<button data-key="${s.key}" class="${i ? '' : 'active'}">${esc(s.title)}</button>`)
    .join('');
  $$('#scenario-switch button').forEach((b) => {
    b.addEventListener('click', () => switchScenario(b.dataset.key));
  });

  $('#graph-legend').innerHTML = [
    ['exogenous', '#8494a0'], ['actuator', '#8ca886'], ['sensor', '#9b9081'],
    ['event', '#d9a441'], ['state', '#a98ba5'], ['outcome', '#e0693a'],
  ].map(([k, c]) => `<span><i style="background:${c}"></i>${k}</span>`).join('');

  const docs = $('#api-docs-link');
  if (docs) docs.href = `${window.FULCRUM_API_RESOLVED || ''}/docs`;

  wireNav();
  wireControls();
  try {
    await load(scenarios[0].key, true);
  } catch (e) {
    $('#loader-stage').innerHTML =
      `<span style="color:var(--ember)">Build failed: ${esc(e.message)}</span>`;
    const sub = $('#loader-sub');
    if (sub) sub.textContent = 'Check the server log, then reload the page.';
    console.error(e);
  }
}

function setProgress(step, message) {
  const frac = Math.min(step / STAGES.length, 1);
  const fill = $('#loader-fill');
  if (gsap()) gsap().to(fill, { width: `${frac * 100}%`, duration: .5, ease: 'power2.out' });
  else fill.style.width = `${frac * 100}%`;
  $('#loader-stage').textContent = message ?? '';
  $$('.loader-step').forEach((el, i) => {
    el.classList.toggle('done', i < step);
    el.classList.toggle('active', i === step);
  });
}

async function load(key, first = false) {
  state.key = key;
  if (first) {
    $('#loader').style.display = 'grid';
    setProgress(0, 'Starting…');
  }
  await API.ensure(key, (st) => setProgress(st.step ?? 0, st.message));
  setProgress(STAGES.length, 'Rendering…');
  state.bundle = await API.bundle(key);
  render();
  if (first) revealApp();
}

function revealApp() {
  const app = $('#app');
  const loader = $('#loader');
  app.classList.add('visible');
  const hide = () => { loader.style.display = 'none'; loader.style.opacity = ''; };

  const g = gsap();
  if (!motionOK()) { hide(); return; }
  // Tween the element, not a selector string, and always arm a fallback:
  // an overlay that fails to dismiss hides the entire application.
  g.to(loader, { opacity: 0, duration: .5, ease: 'power2.inOut', onComplete: hide });
  setTimeout(hide, 1400);

  const chrome = [app.querySelector('.topbar'), ...app.querySelectorAll('nav.side button')];
  const clearChrome = () => chrome.forEach((e) => {
    if (e) { e.style.opacity = ''; e.style.transform = ''; }
  });
  g.from(app.querySelector('.topbar'), { y: -18, opacity: 0, duration: .55, ease: 'power3.out' });
  g.from(app.querySelectorAll('nav.side button'),
    { x: -12, opacity: 0, duration: .4, stagger: .04, delay: .08 });
  setTimeout(clearChrome, 1600);
  animateView();
}

function animateView() {
  const g = gsap();
  if (!motionOK()) return;
  const root = $(`#view-${state.view}`);
  const els = root.querySelectorAll(
    '.eyebrow, .display, .lede, .stat-strip, .finding, .section-rule, .grid, .tbl-wrap, #graph-stage');
  const clear = () => els.forEach((e) => {
    e.style.opacity = ''; e.style.transform = '';
  });
  g.fromTo(els, { y: 14, opacity: 0 },
    { y: 0, opacity: 1, duration: .5, stagger: .045, ease: 'power3.out',
      clearProps: 'all', onComplete: clear });
  // Guaranteed reveal even if the ticker stalls (see charts.js).
  setTimeout(clear, 1600);
}

async function switchScenario(key) {
  if (key === state.key) return;
  $$('#scenario-switch button').forEach((b) =>
    b.classList.toggle('active', b.dataset.key === key));
  const overlay = $('#loader');
  overlay.style.display = 'grid';
  overlay.style.opacity = '1';
  setProgress(0, 'Starting…');
  await load(key);
  const hide = () => { overlay.style.display = 'none'; overlay.style.opacity = ''; };
  const g = gsap();
  if (g) {
    g.to(overlay, { opacity: 0, duration: .45, onComplete: hide });
    setTimeout(hide, 1200);
  } else hide();
  animateView();
}

/* ───────────────────────── navigation ───────────────────────── */

function wireNav() {
  $$('#side-nav button').forEach((b) => {
    b.addEventListener('click', () => {
      const v = b.dataset.view;
      if (v === state.view) return;
      $$('#side-nav button').forEach((x) => x.classList.toggle('active', x === b));
      $$('.view').forEach((x) => x.classList.toggle('active', x.id === `view-${v}`));
      state.view = v;
      $('#content').scrollTop = 0;
      if (v === 'structure') {
        // The canvas has no size until its view is displayed, so the first
        // framing has to wait for layout.
        requestAnimationFrame(() => {
          state.graph3d?.resize();
          state.graph3d?.frameAll();
        });
      }
      if (v === 'overview') drawKpi();
      if (v === 'evidence') drawScatter();
      if (v === 'diagnosis') drawRootCause();
      animateView();
    });
  });

  let t;
  addEventListener('resize', () => {
    clearTimeout(t);
    t = setTimeout(() => {
      state.graph3d?.resize();
      if (state.view === 'overview') drawKpi();
      if (state.view === 'evidence') drawScatter();
      if (state.view === 'diagnosis') drawRootCause();
    }, 160);
  });
}

function wireControls() {
  const cs = $('#conf-slider');
  cs.addEventListener('input', () => {
    $('#conf-val').textContent = (+cs.value).toFixed(2);
    state.graph3d?.setMinConfidence(+cs.value);
  });
  $('#btn-reset-cam').addEventListener('click', () => {
    state.graph3d?.select(null);
    state.graph3d?.frameAll();
    $('#node-card').classList.remove('show');
  });

  const tol = $('#tol-slider');
  tol.addEventListener('input', () => { $('#tol-val').textContent = `${tol.value}%`; });
  const mk = $('#knobs-slider');
  mk.addEventListener('input', () => { $('#knobs-val').textContent = mk.value; });

  $('#btn-recommend').addEventListener('click', runRecommend);
  $('#btn-whatif').addEventListener('click', runWhatIf);
}

/* ───────────────────────── render ───────────────────────── */

function render() {
  const b = state.bundle;
  const sc = b.scenario;
  const ts = b.summary.truth_score;

  $('#brand-sub').textContent = sc.domain;
  $('#ov-domain').textContent = `01 — ${sc.domain}`;
  $('#ov-title').textContent = sc.title;
  $('#ov-desc').textContent = sc.description;
  $('#ov-story').innerHTML = esc(sc.narrative.story ?? '');

  $('#hdr-risk').textContent = pct(b.diagnosis.episode_risk);
  $('#hdr-f1').textContent = ts ? ts.f1.toFixed(2) : '—';
  $('#hdr-edges').textContent = b.graph.edges.length;

  countTo('#m-risk', b.diagnosis.episode_risk * 100, 1, '%');
  countTo('#m-ref', b.diagnosis.reference_risk * 100, 1, '%');
  countTo('#m-edges', b.graph.edges.length, 0);
  countTo('#m-f1', ts ? ts.f1 : 0, 2);
  $('#m-risk-note').textContent = `KPI ${sc.kpi} ${sc.direction} ${sc.threshold}`;
  $('#m-edges-note').textContent = `${b.graph.nodes.length} channels`;
  $('#m-f1-note').textContent = ts
    ? `precision ${ts.precision.toFixed(2)} · recall ${ts.recall.toFixed(2)}` : '';

  $('#ov-narrative').textContent = b.diagnosis.narrative;
  $('#rc-narrative').textContent = b.diagnosis.narrative;

  $('#ov-faults').innerHTML = sc.faults.map((f) => `
    <div class="fault-item">
      <div class="fi-name">${esc(f.name)}</div>
      <div class="fi-target">→ ${esc(f.target)} · t=${f.start}</div>
      <div class="fi-desc">${esc(f.description)}</div>
    </div>`).join('');

  drawKpi();
  buildGraph();
  buildEffects();
  buildRootCause();
  buildKnobs();
  buildDiagnostics();
  $('#rec-results').innerHTML = '<div class="empty">Run the search to find the minimal fix.</div>';
}

/* Motion is a progressive enhancement, never a prerequisite for seeing
 * data. Browsers throttle requestAnimationFrame in a hidden tab, so GSAP
 * stops ticking; anything that animates *into* view would be stuck at its
 * start value. Final state is always written first. */
const motionOK = () => !!gsap() && !document.hidden;

function countTo(sel, value, decimals, suffix = '') {
  const el = $(sel);
  const final = value.toFixed(decimals) + suffix;
  el.textContent = final;
  if (!motionOK()) return;
  const o = { v: 0 };
  gsap().to(o, {
    v: value, duration: 1.1, ease: 'power2.out',
    onUpdate: () => { el.textContent = o.v.toFixed(decimals) + suffix; },
    onComplete: () => { el.textContent = final; },
  });
}

// Guarded: a window resize can fire while the twin is still building.
const drawKpi = () => state.bundle &&
  Charts.kpiTimeline($('#kpi-chart'), state.bundle.kpi_series);

/* ───────── graph ───────── */

function buildGraph() {
  const canvas = $('#graph-canvas');
  if (!state.graph3d) {
    state.graph3d = new CausalGraph3D(canvas, onNodeSelect);
    state.graph3d.onHover = onNodeHover;
  }
  state.graph3d.setData(state.bundle.graph);
  requestAnimationFrame(() => state.graph3d.resize());
}

function onNodeHover(node, mouse) {
  if (!node || !mouse) { Charts.hideTip(); return; }
  Charts.showTip(
    `<div class="tt-title">${node.id}</div>
     <div class="tt-row">${esc(node.description || node.kind)}</div>
     <div class="tt-row" style="margin-top:4px">parents ${node.in_degree} · children ${node.out_degree}</div>`,
    mouse.x, mouse.y);
}

function onNodeSelect(node) {
  const card = $('#node-card');
  if (!node) { card.classList.remove('show'); return; }
  const eff = state.bundle.effects.find((e) => e.variable === node.id);
  const rc = state.bundle.diagnosis.causes.find((c) => c.variable === node.id);
  card.innerHTML = `
    <h4>${esc(node.id)}</h4>
    <div class="nc-desc">${esc(node.description || '')}</div>
    <div class="nc-row"><span>kind</span><span>${node.kind}${node.actionable ? ' · actionable' : ''}</span></div>
    <div class="nc-row"><span>parents / children</span><span>${node.in_degree} / ${node.out_degree}</span></div>
    ${eff ? `<div class="nc-row"><span>correlation</span><span>${sgn(eff.correlation)}</span></div>
             <div class="nc-row"><span>do()-effect</span><span>${Number.isFinite(eff.ate_per_sigma) ? sgn(eff.ate_per_sigma) : '—'}</span></div>
             <div class="nc-row"><span>verdict</span><span class="${vdClass(eff.verdict)}">${eff.verdict}</span></div>` : ''}
    ${rc ? `<div class="nc-row"><span>deviation</span><span>${sgn(rc.deviation_sigma, 2)}σ</span></div>
            <div class="nc-row"><span>structural residual</span><span>${sgn(rc.residual_sigma, 2)}σ</span></div>` : ''}`;
  card.classList.add('show');
  const g = gsap();
  if (g) g.fromTo(card, { y: 12, opacity: 0 }, { y: 0, opacity: 1, duration: .35 });
  state.graph3d.focusNode(node.id);
}

const vdClass = (v) => `vd vd-${String(v).split(' ')[0]}`;

/* ───────── effects ───────── */

function buildEffects() {
  const rows = state.bundle.effects;
  drawScatter();

  const traps = rows
    .filter((r) => ['SPURIOUS', 'SIGN FLIP', 'INERT', 'REVERSE'].includes(r.verdict))
    .sort((a, b) => Math.abs(b.correlation) - Math.abs(a.correlation))
    .slice(0, 5);
  $('#traps').innerHTML = traps.length ? traps.map((r) => `
    <div class="trap">
      <div class="t-top">
        <span class="t-name">${esc(r.variable)}</span>
        <span class="t-nums"><span class="c">${sgn(r.correlation, 2)}</span><s>→</s><span class="a">${Number.isFinite(r.ate_per_sigma) ? sgn(r.ate_per_sigma, 2) : '—'}</span></span>
      </div>
      <div class="t-detail">${esc(r.detail)}</div>
    </div>`).join('')
    : '<div class="empty">No misleading variables in this system.</div>';

  const cols = [
    ['variable', 'variable', 'mono'], ['correlation', 'corr', 'num'],
    ['ate_per_sigma', 'do()-effect', 'num'], ['ci_low', 'CI low', 'num'],
    ['ci_high', 'CI high', 'num'], ['overlap_r2', 'overlap R²', 'num'],
    ['verdict', 'verdict', ''], ['adjustment_set', 'adjusted for', 'mono'],
  ];
  $('#effects-table').innerHTML = `
    <thead><tr>${cols.map(([, l, c]) => `<th class="${c}">${l}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${cols.map(([k, , c]) => {
      let v = r[k];
      if (k === 'verdict') return `<td><span class="${vdClass(v)}">${v}</span></td>`;
      if (typeof v === 'number') v = Number.isFinite(v) ? v.toFixed(3) : '—';
      if (v === null || v === undefined) v = '—';
      return `<td class="${c}">${esc(v)}</td>`;
    }).join('')}</tr>`).join('')}</tbody>`;
}

function drawScatter() {
  if (!state.bundle) return;
  Charts.scatter($('#scatter'), state.bundle.effects, (p) => {
    $$('#side-nav button').find((b) => b.dataset.view === 'structure')?.click();
    setTimeout(() => state.graph3d?.select(p.variable), 120);
  });
}

/* ───────── root cause ───────── */

function buildRootCause() {
  const causes = state.bundle.diagnosis.causes;
  drawRootCause();

  const truth = state.bundle.scenario.faults.map((f) => f.target);
  const found = causes.filter((c) => c.is_root).map((c) => c.variable);
  const hit = truth.filter((t) => found.includes(t));
  const fp = found.filter((f) => !truth.includes(f)).length;
  $('#rc-truth').innerHTML = `
    <div style="font-family:var(--serif);font-size:52px;line-height:1;color:${
      hit.length === truth.length ? 'var(--sage)' : 'var(--amber)'}">${hit.length}<span style="color:var(--faint)">/${truth.length}</span></div>
    <div style="font-size:10px;letter-spacing:.17em;text-transform:uppercase;color:var(--faint);margin:10px 0 20px">faults localised</div>
    <div class="kv"><span>injected</span><span>${truth.map(esc).join('<br>')}</span></div>
    <div class="kv"><span>flagged</span><span>${found.length ? found.map(esc).join('<br>') : '—'}</span></div>
    <div class="kv"><span>false positives</span><span>${fp}</span></div>`;

  const cols = [
    ['variable', 'variable', 'mono'], ['deviation_sigma', 'deviation σ', 'num'],
    ['residual_sigma', 'residual σ', 'num'], ['necessity', 'necessity', 'num'],
    ['sufficiency', 'sufficiency', 'num'], ['attribution', 'blame', 'num'],
    ['is_root', 'verdict', ''],
  ];
  $('#rc-table').innerHTML = `
    <thead><tr>${cols.map(([, l, c]) => `<th class="${c}">${l}</th>`).join('')}</tr></thead>
    <tbody>${causes.map((r) => `<tr>${cols.map(([k, , c]) => {
      let v = r[k];
      if (k === 'is_root') return `<td><span class="vd ${v ? 'vd-SPURIOUS' : 'vd-INERT'}">${v ? 'root cause' : 'symptom'}</span></td>`;
      if (typeof v === 'number') v = v.toFixed(3);
      return `<td class="${c}">${esc(v)}</td>`;
    }).join('')}</tr>`).join('')}</tbody>`;
}

const drawRootCause = () => state.bundle &&
  Charts.rcScatter($('#rc-scatter'), state.bundle.diagnosis.causes);

/* ───────── what-if ───────── */

function buildKnobs() {
  const knobs = state.bundle.knobs;
  state.knobs = {};
  if (!knobs.length) {
    $('#knobs').innerHTML = '<div class="empty">This system exposes no actionable knobs.</div>';
    $('#btn-whatif').disabled = true;
    return;
  }
  $('#btn-whatif').disabled = false;
  $('#knobs').innerHTML = knobs.map((k) => {
    const step = (k.max - k.min) / 120 || 0.001;
    state.knobs[k.id] = k.current;
    return `
      <div style="margin-bottom:22px">
        <div style="display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:8px">
          <span class="mono" style="font-size:12.5px">${esc(k.id)}</span>
          <span class="mono" style="font-size:12.5px;color:var(--ember)" id="kv-${cssId(k.id)}">${fmt(k.current)}${k.unit ? ' ' + esc(k.unit) : ''}</span>
        </div>
        <input type="range" data-knob="${esc(k.id)}" min="${k.min}" max="${k.max}" step="${step}" value="${k.current}" style="width:100%" />
        <div style="display:flex;justify-content:space-between;font-size:10.5px;color:var(--faint);margin-top:6px">
          <span>${fmt(k.min)}</span><span>now ${fmt(k.current)}</span><span>${fmt(k.max)}</span>
        </div>
      </div>`;
  }).join('');

  $$('#knobs input[type=range]').forEach((inp) => {
    inp.addEventListener('input', () => {
      const id = inp.dataset.knob;
      state.knobs[id] = +inp.value;
      const k = knobs.find((x) => x.id === id);
      $(`#kv-${cssId(id)}`).textContent = fmt(+inp.value) + (k.unit ? ' ' + k.unit : '');
    });
  });
}

const cssId = (s) => s.replace(/[^a-zA-Z0-9_-]/g, '_');
const fmt = (v) => Math.abs(v) >= 1000 ? v.toFixed(0)
  : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3);

async function runWhatIf() {
  const btn = $('#btn-whatif');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Replaying twin…';
  try {
    const out = await API.simulate(state.key, state.knobs);
    const delta = out.baseline_risk - out.post_risk;
    $('#wi-result').innerHTML = `
      <div style="display:flex;align-items:baseline;gap:14px;font-family:var(--serif);font-size:34px;line-height:1">
        <span style="color:var(--ember)">${pct(out.baseline_risk)}</span>
        <span style="font-family:var(--sans);font-size:16px;color:var(--faint)">→</span>
        <span style="color:var(--sage)">${pct(out.post_risk)}</span>
      </div>
      <p class="note" style="margin-top:12px">
        ${delta >= 0 ? 'Removes' : 'Adds'} <b style="color:var(--ivory)">${pct(Math.abs(delta))}</b>
        of failure risk over this episode.
      </p>`;
    Charts.beforeAfter($('#wi-chart'), out.kpi_before, out.kpi_after,
      state.bundle.kpi_series.threshold);
    const side = Object.entries(out.channels)
      .filter(([k]) => !(k in state.knobs))
      .map(([k, v]) => ({ name: k, value: v.delta_sigma }))
      .filter((d) => Math.abs(d.value) > 0.12)
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 11);
    Charts.bars($('#wi-bars'), side);
  } catch (e) {
    $('#wi-result').innerHTML = `<div class="empty">${esc(e.message)}</div>`;
  }
  btn.disabled = false;
  btn.textContent = 'Run what-if';
}

/* ───────── recommendation ───────── */

async function runRecommend() {
  const btn = $('#btn-recommend');
  const tol = +$('#tol-slider').value / 100;
  const mk = +$('#knobs-slider').value;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Searching…';
  const started = Date.now();
  const tick = () => {
    const s = Math.round((Date.now() - started) / 1000);
    const el = $('#rec-progress');
    if (el) el.textContent = `${s}s`;
  };
  $('#rec-results').innerHTML =
    '<div class="empty"><span class="spinner"></span> Re-simulating the twin for every ' +
    'candidate intervention… <span id="rec-progress" class="mono">0s</span></div>';
  try {
    const res = await API.recommend(state.key, tol, mk, tick);
    const recs = res.recommendations;
    if (!recs.length) {
      $('#rec-results').innerHTML =
        '<div class="empty">No actionable knob reaches the outcome in this graph.</div>';
    } else {
      const best = recs[0];
      $('#rec-results').innerHTML = `
        <div class="finding" style="margin:22px 0 26px">
          ${best.feasible
            ? esc(best.rationale)
            : `No intervention reaches the ${(tol * 100).toFixed(0)}% target. Best available: ${esc(best.rationale)}`}
        </div>
        <div class="grid split-wide">
          <div>${recs.map((r, i) => renderRec(r, i === 0)).join('')}</div>
          <div>
            <div class="section-label">Side effects of the top fix</div>
            <svg class="chart" id="rec-bars" height="300"></svg>
          </div>
        </div>`;
      Charts.bars($('#rec-bars'),
        Object.entries(best.side_effects)
          .map(([k, v]) => ({ name: k, value: v }))
          .sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 10));
      if (motionOK()) {
        gsap().from('#rec-results .rec', { y: 12, opacity: 0, duration: .45, stagger: .05 });
      }
    }
  } catch (e) {
    $('#rec-results').innerHTML = `<div class="empty">${esc(e.message)}</div>`;
  }
  btn.disabled = false;
  btn.textContent = 'Find minimal fix';
}

function renderRec(r, best) {
  return `
    <div class="rec ${best ? 'best' : ''}">
      <div>
        <div class="rec-action">${esc(r.intervention.label)}</div>
        <div class="rec-meta">
          ${r.n_knobs} knob${r.n_knobs > 1 ? 's' : ''} ·
          ${r.effort_sigma.toFixed(2)}σ of movement ·
          ${r.feasible ? 'meets target' : 'falls short'}
        </div>
      </div>
      <div class="rec-nums">
        <div><div class="v" style="color:var(--ember)">${pct(r.baseline_risk)}</div><div class="k">before</div></div>
        <div><div class="v" style="color:var(--sage)">${pct(r.post_risk)}</div><div class="k">after</div></div>
      </div>
    </div>`;
}

/* ───────── diagnostics ───────── */

function buildDiagnostics() {
  const s = state.bundle.summary;
  const kv = (o) => Object.entries(o ?? {}).map(([k, v]) => `
    <div class="kv"><span>${esc(k)}</span><span>${
      esc(typeof v === 'object' ? JSON.stringify(v) : v)}</span></div>`).join('');

  $('#diag-timings').innerHTML = kv(s.timings);
  const ts = s.truth_score;
  $('#diag-score').innerHTML = ts ? kv({
    precision: ts.precision, recall: ts.recall, f1: ts.f1,
    'structural hamming': ts.shd, 'true positives': ts.true_positives,
    'false positives': ts.false_positives, 'false negatives': ts.false_negatives,
    reversed: ts.reversed,
    missed: (ts.missing ?? []).map((e) => `${e[0]}→${e[1]}`).join(', ') || 'none',
    invented: (ts.spurious ?? []).map((e) => `${e[0]}→${e[1]}`).join(', ') || 'none',
  }) : '<div class="empty">No ground-truth graph for this system.</div>';

  $('#diag-log').innerHTML = (s.log ?? []).map((l) =>
    `<div class="mono" style="font-size:11.5px;color:var(--muted);padding:5px 0">${esc(l)}</div>`).join('');

  const d = s.discovery ?? {};
  $('#diag-disc').innerHTML = kv({
    'candidate edges': d.candidate_edges, 'edges kept': d.kept_edges,
    bootstraps: d.n_bootstrap,
    'per method': d.method_edge_counts,
    differenced: (d.differenced ?? []).join(', ') || 'none',
    seconds: JSON.stringify(d.method_seconds ?? {}),
  });
}

/* Exposed for debugging and for driving the UI from the console. */
window.__fulcrum = state;

/* ───────── go ───────── */

if (document.readyState === 'loading') {
  addEventListener('DOMContentLoaded', boot);
} else boot();
