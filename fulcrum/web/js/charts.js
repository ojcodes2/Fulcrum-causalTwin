/* Hand-rolled charts.
 *
 * Deliberately not a charting library: these need to match the theme exactly,
 * animate under GSAP, and stay legible on a dark background. Three small,
 * purpose-built renderers are less code than configuring a general one.
 */
window.Charts = (() => {
  const SVG = 'http://www.w3.org/2000/svg';
  const el = (n, a = {}) => {
    const e = document.createElementNS(SVG, n);
    for (const k in a) e.setAttribute(k, a[k]);
    return e;
  };
  const tip = () => document.getElementById('tooltip');
  // See app.js: browsers throttle requestAnimationFrame when a tab is not
  // actually being painted, so GSAP's ticker can stall indefinitely. Any
  // tween that starts from an invisible state would then leave the chart
  // blank. Every animation here is paired with a timer-based finalizer --
  // timers still fire when rAF does not -- so the finished state is
  // guaranteed whether or not a single frame is ever rendered.
  const motionOK = () => !!window.gsap && !document.hidden;

  function animateAttr(node, fromAttrs, toAttrs, opts = {}) {
    const finalize = () => {
      for (const k in toAttrs) node.setAttribute(k, toAttrs[k]);
    };
    if (!motionOK()) { finalize(); return; }
    window.gsap.fromTo(node, { attr: fromAttrs },
      { attr: toAttrs, ...opts, onComplete: finalize });
    const ms = ((opts.delay || 0) + (opts.duration || 0)) * 1000 + 500;
    setTimeout(finalize, ms);
  }

  function showTip(html, x, y) {
    const t = tip();
    t.innerHTML = html;
    t.style.opacity = '1';
    const r = t.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > innerWidth - 10) left = x - r.width - 14;
    if (top + r.height > innerHeight - 10) top = y - r.height - 14;
    t.style.left = `${left}px`;
    t.style.top = `${top}px`;
  }
  const hideTip = () => { tip().style.opacity = '0'; };

  /* ─────────────── KPI timeline (canvas) ─────────────── */

  function kpiTimeline(canvas, { values, threshold, direction, name,
                                 episode_from, episode_to }) {
    const dpr = Math.min(devicePixelRatio, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    const pad = { l: 46, r: 14, t: 14, b: 22 };
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const lo = Math.min(...values, threshold) * 0.95;
    const hi = Math.max(...values, threshold) * 1.06;
    const X = (i) => pad.l + (i / (values.length - 1)) * iw;
    const Y = (v) => pad.t + ih - ((v - lo) / (hi - lo)) * ih;

    // gridlines
    g.strokeStyle = 'rgba(243,238,229,.07)';
    g.fillStyle = '#6B6155';
    g.font = '11px "JetBrains Mono", monospace';
    g.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const v = lo + (hi - lo) * (i / 4), y = Y(v);
      g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
      g.fillText(v.toFixed(2), 6, y + 3.5);
    }

    // episode shading: the window currently under investigation
    if (episode_to > episode_from) {
      g.fillStyle = 'rgba(224,105,58,.07)';
      g.fillRect(X(episode_from), pad.t, X(episode_to - 1) - X(episode_from), ih);
      g.fillStyle = '#E0693A';
      g.font = '10px Inter, sans-serif';
      g.fillText('episode under analysis', X(episode_from) + 6, pad.t + 13);
    }

    // violation band
    const ty = Y(threshold);
    g.fillStyle = 'rgba(224,105,58,.06)';
    if (direction === 'above') g.fillRect(pad.l, pad.t, iw, ty - pad.t);
    else g.fillRect(pad.l, ty, iw, pad.t + ih - ty);

    // area under the line
    const grad = g.createLinearGradient(0, pad.t, 0, pad.t + ih);
    grad.addColorStop(0, 'rgba(224,105,58,.22)');
    grad.addColorStop(1, 'rgba(224,105,58,0)');
    g.beginPath();
    g.moveTo(X(0), pad.t + ih);
    values.forEach((v, i) => g.lineTo(X(i), Y(v)));
    g.lineTo(X(values.length - 1), pad.t + ih);
    g.closePath();
    g.fillStyle = grad; g.fill();

    // series
    g.beginPath();
    values.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))));
    g.strokeStyle = '#E0693A'; g.lineWidth = 1.4; g.stroke();

    // violations
    g.fillStyle = '#E0693A';
    values.forEach((v, i) => {
      const bad = direction === 'above' ? v > threshold : v < threshold;
      if (bad) { g.beginPath(); g.arc(X(i), Y(v), 1.7, 0, 7); g.fill(); }
    });

    // threshold
    g.setLineDash([5, 4]);
    g.beginPath(); g.moveTo(pad.l, ty); g.lineTo(w - pad.r, ty);
    g.strokeStyle = '#E0693A'; g.lineWidth = 1.2; g.stroke();
    g.setLineDash([]);
    g.fillStyle = '#E0693A';
    g.font = '10px Inter, sans-serif';
    g.fillText(`threshold ${threshold}`, w - pad.r - 92, ty - 6);
  }

  /* ─────────────── correlation vs causation scatter ─────────────── */

  const VERDICT_FILL = {
    GENUINE: '#8CA886', MASKED: '#A3BC9C', INFLATED: '#D9A441',
    SPURIOUS: '#E0693A', 'SIGN FLIP': '#C4553F', INERT: '#6B6155',
    NEGLIGIBLE: '#6B6155', 'WEAK OVERLAP': '#A98BA5', UNCERTAIN: '#8494A0',
    'NOT IDENTIFIED': '#6B6155', REVERSE: '#E0693A', UNSTABLE: '#6B6155',
  };

  function scatter(svg, rows, onPick) {
    svg.innerHTML = '';
    const w = svg.clientWidth, h = svg.clientHeight;
    const pad = { l: 56, r: 18, t: 18, b: 44 };
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;

    const pts = rows.map((r) => ({
      ...r, y: Number.isFinite(r.ate_per_sigma) ? r.ate_per_sigma : 0,
    }));
    const lim = Math.max(
      0.12, ...pts.map((p) => Math.abs(p.correlation)), ...pts.map((p) => Math.abs(p.y)),
    ) * 1.14;
    const X = (v) => pad.l + ((v + lim) / (2 * lim)) * iw;
    const Y = (v) => pad.t + ih - ((v + lim) / (2 * lim)) * ih;

    const gr = el('g');
    svg.appendChild(gr);

    for (let i = 0; i <= 4; i++) {
      const v = -lim + (2 * lim) * (i / 4);
      gr.appendChild(el('line', { x1: pad.l, x2: w - pad.r, y1: Y(v), y2: Y(v),
        stroke: 'rgba(243,238,229,.055)' }));
      gr.appendChild(el('line', { y1: pad.t, y2: pad.t + ih, x1: X(v), x2: X(v),
        stroke: 'rgba(243,238,229,.055)' }));
      const tx = el('text', { x: 10, y: Y(v) + 4, fill: '#6B6155',
        'font-size': 10, 'font-family': 'JetBrains Mono, monospace' });
      tx.textContent = v.toFixed(2);
      gr.appendChild(tx);
      const ty = el('text', { x: X(v), y: h - 26, fill: '#6B6155', 'font-size': 10,
        'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace' });
      ty.textContent = v.toFixed(2);
      gr.appendChild(ty);
    }

    // zero axes
    gr.appendChild(el('line', { x1: pad.l, x2: w - pad.r, y1: Y(0), y2: Y(0),
      stroke: 'rgba(243,238,229,.16)' }));
    gr.appendChild(el('line', { x1: X(0), x2: X(0), y1: pad.t, y2: pad.t + ih,
      stroke: 'rgba(243,238,229,.16)' }));

    // the diagonal: where correlation would equal causation
    gr.appendChild(el('line', {
      x1: X(-lim), y1: Y(-lim), x2: X(lim), y2: Y(lim),
      stroke: 'rgba(169,139,165,.45)', 'stroke-dasharray': '5 4',
    }));
    const dl = el('text', { x: X(lim) - 6, y: Y(lim) + 16, fill: '#A98BA5',
      'font-size': 10, 'text-anchor': 'end' });
    dl.textContent = 'correlation = causation';
    gr.appendChild(dl);

    const xl = el('text', { x: pad.l + iw / 2, y: h - 7, fill: '#9B9081',
      'font-size': 11, 'text-anchor': 'middle' });
    xl.textContent = 'observational correlation with KPI';
    svg.appendChild(xl);
    const yl = el('text', { x: 14, y: pad.t + ih / 2, fill: '#9B9081',
      'font-size': 11, 'text-anchor': 'middle',
      transform: `rotate(-90 14 ${pad.t + ih / 2})` });
    yl.textContent = 'interventional effect per σ';
    svg.appendChild(yl);

    pts.forEach((p, i) => {
      const fill = VERDICT_FILL[p.verdict] ?? '#7f8da8';
      const g2 = el('g', { style: 'cursor:pointer' });
      const c = el('circle', { cx: X(p.correlation), cy: Y(p.y), r: 6,
        fill, 'fill-opacity': .85, stroke: '#15120F', 'stroke-width': 1.5 });
      g2.appendChild(c);
      const t = el('text', { x: X(p.correlation), y: Y(p.y) - 11, fill: '#CFC6B8',
        'font-size': 9.5, 'text-anchor': 'middle',
        'font-family': 'JetBrains Mono, monospace', opacity: 1 });
      t.textContent = p.variable;
      g2.appendChild(t);

      g2.addEventListener('mousemove', (e) => {
        showTip(
          `<div class="tt-title">${p.variable}</div>
           <div class="tt-row">correlation <b>${p.correlation >= 0 ? '+' : ''}${p.correlation.toFixed(3)}</b></div>
           <div class="tt-row">do()-effect <b>${p.y >= 0 ? '+' : ''}${p.y.toFixed(3)}</b></div>
           <div class="tt-row" style="margin-top:5px;color:${fill}">${p.detail ?? p.verdict}</div>`,
          e.clientX, e.clientY);
        c.setAttribute('r', 9);
      });
      g2.addEventListener('mouseleave', () => { hideTip(); c.setAttribute('r', 6); });
      g2.addEventListener('click', () => onPick?.(p));
      gr.appendChild(g2);

      animateAttr(c, { r: 0 }, { r: 6 },
        { duration: .5, delay: i * 0.012, ease: 'back.out(2)' });
      animateAttr(t, { opacity: 0 }, { opacity: 1 },
        { duration: .4, delay: 0.25 + i * 0.012 });
    });
  }

  /* ─────────────── root-cause scatter ─────────────── */

  function rcScatter(svg, rows) {
    svg.innerHTML = '';
    const w = svg.clientWidth, h = svg.clientHeight;
    const pad = { l: 52, r: 18, t: 18, b: 44 };
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;

    const xs = rows.map((r) => r.deviation_sigma);
    const ys = rows.map((r) => r.residual_sigma);
    const xlim = Math.max(3, ...xs.map(Math.abs)) * 1.12;
    const ylim = Math.max(3, ...ys.map(Math.abs)) * 1.15;
    const X = (v) => pad.l + ((v + xlim) / (2 * xlim)) * iw;
    const Y = (v) => pad.t + ih - ((v + ylim) / (2 * ylim)) * ih;

    const gr = el('g'); svg.appendChild(gr);
    gr.appendChild(el('line', { x1: pad.l, x2: w - pad.r, y1: Y(0), y2: Y(0),
      stroke: 'rgba(243,238,229,.15)' }));
    gr.appendChild(el('line', { x1: X(0), x2: X(0), y1: pad.t, y2: pad.t + ih,
      stroke: 'rgba(243,238,229,.15)' }));

    [2, -2].forEach((th) => {
      gr.appendChild(el('line', { x1: pad.l, x2: w - pad.r, y1: Y(th), y2: Y(th),
        stroke: 'rgba(224,105,58,.3)', 'stroke-dasharray': '5 4' }));
    });
    const thl = el('text', { x: w - pad.r, y: Y(2) - 6, fill: '#E0693A',
      'font-size': 10, 'text-anchor': 'end' });
    thl.textContent = 'intrinsic-fault threshold (±2σ)';
    gr.appendChild(thl);

    const xl = el('text', { x: pad.l + iw / 2, y: h - 7, fill: '#9B9081',
      'font-size': 11, 'text-anchor': 'middle' });
    xl.textContent = 'deviation from normal (σ)  →  looks abnormal';
    svg.appendChild(xl);
    const yl = el('text', { x: 13, y: pad.t + ih / 2, fill: '#9B9081',
      'font-size': 11, 'text-anchor': 'middle',
      transform: `rotate(-90 13 ${pad.t + ih / 2})` });
    yl.textContent = 'structural residual (σ)  →  is abnormal';
    svg.appendChild(yl);

    rows.forEach((p, i) => {
      const fill = p.is_root ? '#E0693A' : '#8494A0';
      const r = 5 + Math.min(p.attribution, 1) * 11;
      const g2 = el('g', { style: 'cursor:pointer' });
      const c = el('circle', { cx: X(p.deviation_sigma), cy: Y(p.residual_sigma),
        r, fill, 'fill-opacity': p.is_root ? .9 : .6,
        stroke: p.is_root ? '#F0A080' : '#15120F', 'stroke-width': 1.4 });
      g2.appendChild(c);
      if (p.is_root || Math.abs(p.deviation_sigma) > 4) {
        const t = el('text', { x: X(p.deviation_sigma), y: Y(p.residual_sigma) - r - 5,
          fill: p.is_root ? '#F0A080' : '#9B9081', 'font-size': 9.5,
          'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace' });
        t.textContent = p.variable;
        g2.appendChild(t);
      }
      g2.addEventListener('mousemove', (e) => showTip(
        `<div class="tt-title">${p.variable}</div>
         <div class="tt-row">deviation <b>${p.deviation_sigma >= 0 ? '+' : ''}${p.deviation_sigma.toFixed(2)}σ</b></div>
         <div class="tt-row">residual <b>${p.residual_sigma >= 0 ? '+' : ''}${p.residual_sigma.toFixed(2)}σ</b></div>
         <div class="tt-row">necessity <b>${(p.necessity * 100).toFixed(0)}%</b> · sufficiency <b>${(p.sufficiency * 100).toFixed(0)}%</b></div>
         ${p.is_root ? '<div class="tt-row" style="color:#E0693A;margin-top:4px">flagged as intrinsically faulty</div>' : ''}`,
        e.clientX, e.clientY));
      g2.addEventListener('mouseleave', hideTip);
      gr.appendChild(g2);

      animateAttr(c, { r: 0 }, { r },
        { duration: .55, delay: i * 0.015, ease: 'back.out(1.7)' });
    });
  }

  /* ─────────────── horizontal bars ─────────────── */

  function bars(svg, data, { label = 'change (σ)' } = {}) {
    svg.innerHTML = '';
    if (!data.length) {
      const t = el('text', { x: '50%', y: '50%', fill: '#6B6155',
        'font-size': 12, 'text-anchor': 'middle' });
      t.textContent = 'no material side effects';
      svg.appendChild(t);
      return;
    }
    const w = svg.clientWidth;
    const rowH = 26;
    const h = Math.max(data.length * rowH + 40, 80);
    svg.setAttribute('height', h);
    const pad = { l: 150, r: 46, t: 10, b: 26 };
    const iw = w - pad.l - pad.r;
    const lim = Math.max(...data.map((d) => Math.abs(d.value))) * 1.12 || 1;
    const X = (v) => pad.l + ((v + lim) / (2 * lim)) * iw;

    svg.appendChild(el('line', { x1: X(0), x2: X(0), y1: pad.t,
      y2: pad.t + data.length * rowH, stroke: 'rgba(243,238,229,.18)' }));

    data.forEach((d, i) => {
      const y = pad.t + i * rowH + 4;
      const pos = d.value >= 0;
      const x0 = pos ? X(0) : X(d.value);
      const bw = Math.abs(X(d.value) - X(0));
      const rect = el('rect', { x: x0, y, width: bw, height: rowH - 10, rx: 3,
        fill: pos ? '#E0693A' : '#8CA886', 'fill-opacity': .78 });
      svg.appendChild(rect);

      const nm = el('text', { x: pad.l - 10, y: y + rowH / 2 - 1, fill: '#CFC6B8',
        'font-size': 11, 'text-anchor': 'end',
        'font-family': 'JetBrains Mono, monospace' });
      nm.textContent = d.name;
      svg.appendChild(nm);

      const vl = el('text', { x: pos ? X(d.value) + 7 : X(d.value) - 7,
        y: y + rowH / 2 - 1, fill: pos ? '#F0A080' : '#A3BC9C', 'font-size': 10.5,
        'text-anchor': pos ? 'start' : 'end',
        'font-family': 'JetBrains Mono, monospace', opacity: 1 });
      vl.textContent = `${d.value >= 0 ? '+' : ''}${d.value.toFixed(2)}`;
      svg.appendChild(vl);

      animateAttr(rect, { width: 0 }, { width: bw },
        { duration: .6, delay: i * .035, ease: 'power3.out' });
      animateAttr(vl, { opacity: 0 }, { opacity: 1 },
        { duration: .3, delay: .25 + i * .035 });
    });

    const xl = el('text', { x: pad.l + iw / 2, y: h - 6, fill: '#6B6155',
      'font-size': 10.5, 'text-anchor': 'middle' });
    xl.textContent = label;
    svg.appendChild(xl);
  }

  /* ─────────────── what-if before/after ─────────────── */

  function beforeAfter(canvas, before, after, threshold) {
    const dpr = Math.min(devicePixelRatio, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);

    const pad = { l: 46, r: 14, t: 16, b: 26 };
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const all = [...before, ...after, threshold];
    const lo = Math.min(...all) * 0.95, hi = Math.max(...all) * 1.06;
    const X = (i, n) => pad.l + (i / (n - 1)) * iw;
    const Y = (v) => pad.t + ih - ((v - lo) / (hi - lo)) * ih;

    g.strokeStyle = 'rgba(243,238,229,.07)';
    g.fillStyle = '#6B6155';
    g.font = '11px "JetBrains Mono", monospace';
    for (let i = 0; i <= 4; i++) {
      const v = lo + (hi - lo) * (i / 4), y = Y(v);
      g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
      g.fillText(v.toFixed(2), 6, y + 3.5);
    }

    const line = (arr, color, width) => {
      g.beginPath();
      arr.forEach((v, i) => (i ? g.lineTo(X(i, arr.length), Y(v))
                               : g.moveTo(X(i, arr.length), Y(v))));
      g.strokeStyle = color; g.lineWidth = width; g.stroke();
    };
    line(before, 'rgba(224,105,58,.85)', 1.3);
    line(after, 'rgba(140,168,134,.95)', 1.6);

    const ty = Y(threshold);
    g.setLineDash([5, 4]);
    g.beginPath(); g.moveTo(pad.l, ty); g.lineTo(w - pad.r, ty);
    g.strokeStyle = 'rgba(243,238,229,.4)'; g.lineWidth = 1.1; g.stroke();
    g.setLineDash([]);

    g.font = '11px Inter, sans-serif';
    g.fillStyle = '#E0693A'; g.fillText('● observed', pad.l + 4, pad.t + 12);
    g.fillStyle = '#8CA886'; g.fillText('● counterfactual', pad.l + 84, pad.t + 12);
  }

  return { kpiTimeline, scatter, rcScatter, bars, beforeAfter, showTip, hideTip };
})();
