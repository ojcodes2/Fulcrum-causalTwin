/* Vercel build step.
 *
 * The dashboard is static, but it needs to know where the engine lives.
 * Rather than hard-code a URL into the repo, write config.js at build time
 * from the FULCRUM_API_BASE environment variable set in the Vercel project.
 *
 * With no variable set the file stays same-origin, so the single-container
 * deployment and local development keep working unchanged.
 */
const fs = require('fs');
const path = require('path');

const base = (process.env.FULCRUM_API_BASE || '').trim().replace(/\/+$/, '');
const out = path.join(__dirname, '..', 'fulcrum', 'web', 'config.js');

if (!base) {
  console.warn(
    '[fulcrum] FULCRUM_API_BASE is not set — the dashboard will call its own\n' +
    '          origin for the API, which will 404 on a static host.\n' +
    '          Set it to your Render URL, e.g. https://fulcrum-api.onrender.com'
  );
} else if (!/^https?:\/\//.test(base)) {
  console.error(`[fulcrum] FULCRUM_API_BASE must be an absolute URL, got "${base}"`);
  process.exit(1);
}

// ASCII only: this file is regenerated on a host whose default encoding
// we do not control, and a mangled byte here breaks the whole dashboard.
fs.writeFileSync(out,
  `/* Generated at build time - do not edit. */\n` +
  `window.FULCRUM_API_BASE = ${JSON.stringify(base)};\n`,
  'utf8');

console.log(`[fulcrum] wrote ${path.relative(process.cwd(), out)} -> ` +
            `${base || '(same origin)'}`);
