/* Thin API wrapper. */
window.API = (() => {
  // Same-origin by default; set by config.js when the dashboard and the
  // engine are deployed to different hosts.
  const base = String(window.FULCRUM_API_BASE || '').replace(/\/+$/, '');
  window.FULCRUM_API_RESOLVED = base || window.location.origin;

  /* Structure learning is CPU-bound Python holding the GIL, which can
   * briefly starve the server and drop a poll. Those failures are
   * transient and must not abort a build that is progressing fine, so
   * requests retry with backoff before giving up. */
  async function req(path, opts = {}, retries = 3) {
    let lastErr;
    for (let attempt = 0; attempt <= retries; attempt++) {
      try {
        const r = await fetch(base + path, {
          headers: { 'Content-Type': 'application/json' },
          ...opts,
        });
        if (!r.ok) {
          let detail = r.statusText;
          try { detail = (await r.json()).detail ?? detail; } catch (_) {}
          const err = new Error(`${r.status}: ${detail}`);
          // Client errors are real; do not hammer the server over them.
          if (r.status >= 400 && r.status < 500) throw err;
          lastErr = err;
        } else {
          return r.json();
        }
      } catch (e) {
        if (/^4\d\d:/.test(e.message)) throw e;
        lastErr = e;
      }
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 600 * (attempt + 1)));
      }
    }
    throw lastErr;
  }

  const get = (p) => req(p);
  const post = (p, body) => req(p, { method: 'POST', body: JSON.stringify(body ?? {}) });

  /** One attempt, no retry — used by the wake loop, which does its own. */
  async function ping() {
    const r = await fetch(`${base}/health`, { cache: 'no-store' });
    if (!r.ok) throw new Error(String(r.status));
    return r.json();
  }

  return {
    base,
    ping,

    /** Wait for the engine to answer.
     *
     * Free hosting tiers suspend idle services, and the first request
     * after that has to wait for a container to start — far longer than
     * any sensible per-request retry. Rather than let the dashboard look
     * broken, poll /health and report how long we have been waiting.
     */
    async wake(onWait, timeoutMs = 180000) {
      const t0 = Date.now();
      for (let attempt = 0; ; attempt++) {
        try {
          return await ping();
        } catch (e) {
          const waited = Date.now() - t0;
          if (waited > timeoutMs) {
            throw new Error(
              `The engine did not respond within ${Math.round(timeoutMs / 1000)}s.`);
          }
          onWait?.(Math.round(waited / 1000), attempt);
          await new Promise((r) => setTimeout(r, 2000));
        }
      }
    },

    scenarios: () => get('/scenarios'),
    build: (k) => post(`/twin/${k}/build`),
    status: (k) => get(`/twin/${k}/status`),
    bundle: (k) => get(`/twin/${k}/bundle`),
    simulate: (k, assignments) => post(`/twin/${k}/simulate`, { assignments }),
    /** Start the search and poll until it finishes. */
    async recommend(k, tolerance, max_knobs, onTick) {
      await post(`/twin/${k}/recommend`, { tolerance, max_knobs, top_k: 6 });
      let misses = 0;
      for (;;) {
        await new Promise((r) => setTimeout(r, 900));
        let st;
        try {
          st = await get(`/twin/${k}/recommend/status`);
          misses = 0;
        } catch (e) {
          if (++misses > 10) throw e;
          continue;
        }
        if (st.state === 'done') return st;
        if (st.state === 'error') throw new Error(st.message);
        onTick?.();
      }
    },

    /** Build a twin, reporting progress until it is ready. */
    async ensure(key, onProgress) {
      let st = await API.status(key);
      if (st.state !== 'ready') st = await API.build(key);
      let misses = 0;
      while (st.state === 'building') {
        onProgress?.(st);
        await new Promise((r) => setTimeout(r, 800));
        try {
          st = await API.status(key);
          misses = 0;
        } catch (e) {
          // A dropped poll mid-build is survivable; keep waiting.
          if (++misses > 12) throw e;
        }
      }
      if (st.state === 'error') throw new Error(st.message);
      onProgress?.(st);
      return st;
    },
  };
})();
