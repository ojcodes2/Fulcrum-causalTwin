/* Three.js causal graph.
 *
 * The layout is deliberately not a force-directed hairball. Causal structure
 * has a direction, so depth (x) is the node's topological generation: causes
 * sit left, consequences right, and the KPI lands at the far edge. Nodes are
 * spread over y/z within their layer, which is what the third dimension is
 * actually buying -- a dense DAG that would overlap badly in 2D stays legible.
 *
 * Edges carry animated particles flowing source -> target, so the direction of
 * causation is visible at a glance rather than inferred from arrowheads.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const KIND_COLOR = {
  exogenous: 0x8494a0,  // slate
  actuator:  0x8ca886,  // sage
  sensor:    0x9b9081,  // warm grey
  event:     0xd9a441,  // amber
  state:     0xa98ba5,  // mauve
  kpi:       0xe0693a,  // ember
};
const GROUND = 0x110e0c;

export class CausalGraph3D {
  constructor(canvas, onSelect) {
    this.canvas = canvas;
    this.onSelect = onSelect || (() => {});
    this.nodes = [];
    this.edges = [];
    this.selected = null;
    this.hovered = null;
    this.minConf = 0.45;
    this.raw = null;
    this._disposed = false;

    this.scene = new THREE.Scene();
    // Density is re-derived from the scene's extent in frameAll(). A fixed
    // value is wrong by construction here: the camera pulls back as the
    // graph grows, and exponential fog squared over that distance erases
    // the whole scene.
    this.scene.fog = new THREE.FogExp2(GROUND, 0.004);

    this.camera = new THREE.PerspectiveCamera(46, 1, 0.1, 600);
    this.camera.position.set(0, 6, 46);

    this.renderer = new THREE.WebGLRenderer({
      canvas, antialias: true, alpha: true,
    });
    this.renderer.setClearColor(GROUND, 1);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.55;
    this.controls.minDistance = 10;
    this.controls.maxDistance = 150;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const key = new THREE.DirectionalLight(0xffe6d2, 1.1);
    key.position.set(20, 30, 25);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x7f93a8, 0.7);
    rim.position.set(-25, -10, -20);
    this.scene.add(rim);

    this.root = new THREE.Group();
    this.scene.add(this.root);

    this._addStarfield();

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-10, -10);
    this.clock = new THREE.Clock();

    this._bind();
    this.resize();
    this._loop();
  }

  _addStarfield() {
    const n = 420;
    const pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const r = 110 + Math.random() * 150;
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      pos[i * 3]     = r * Math.sin(ph) * Math.cos(th);
      pos[i * 3 + 1] = r * Math.sin(ph) * Math.sin(th);
      pos[i * 3 + 2] = r * Math.cos(ph);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.scene.add(new THREE.Points(g, new THREE.PointsMaterial({
      color: 0x4a403a, size: 0.7, transparent: true, opacity: 0.5,
      sizeAttenuation: true, depthWrite: false,
    })));
  }

  _bind() {
    const rect = () => this.canvas.getBoundingClientRect();
    this.canvas.addEventListener('pointermove', (e) => {
      const r = rect();
      this.pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
      this.pointer.y = -((e.clientY - r.top) / r.height) * 2 + 1;
      this._mouse = { x: e.clientX, y: e.clientY };
    });
    this.canvas.addEventListener('pointerleave', () => {
      this.pointer.set(-10, -10);
    });
    this.canvas.addEventListener('click', () => {
      if (this.hovered) this.select(this.hovered.userData.id);
      else this.select(null);
    });
  }

  /* ───────────────────────── build ───────────────────────── */

  setData(payload) {
    this.raw = payload;
    this.rebuild();
  }

  setMinConfidence(v) {
    this.minConf = v;
    this.rebuild();
  }

  rebuild() {
    if (!this.raw) return;
    while (this.root.children.length) {
      const c = this.root.children.pop();
      c.traverse?.((o) => {
        o.geometry?.dispose?.();
        if (o.material) {
          (Array.isArray(o.material) ? o.material : [o.material])
            .forEach((m) => m.dispose());
        }
      });
    }
    this.nodes = [];
    this.edges = [];

    const nodes = this.raw.nodes;
    const edges = this.raw.edges.filter((e) => e.confidence >= this.minConf);

    // Topological generation = causal depth. Computed by longest path so a
    // node always sits to the right of everything that causes it.
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const parents = new Map(nodes.map((n) => [n.id, []]));
    edges.forEach((e) => {
      if (byId.has(e.source) && byId.has(e.target)) parents.get(e.target).push(e.source);
    });
    const depth = new Map();
    const seen = new Set();
    const calc = (id, guard) => {
      if (depth.has(id)) return depth.get(id);
      if (guard.has(id)) return 0;
      guard.add(id);
      const ps = parents.get(id) || [];
      const d = ps.length ? Math.max(...ps.map((p) => calc(p, guard) + 1)) : 0;
      guard.delete(id);
      depth.set(id, d);
      return d;
    };
    nodes.forEach((n) => calc(n.id, seen));

    const layers = new Map();
    nodes.forEach((n) => {
      const d = depth.get(n.id) || 0;
      if (!layers.has(d)) layers.set(d, []);
      layers.get(d).push(n);
    });

    const maxDepth = Math.max(...layers.keys(), 1);
    const spanX = Math.min(48, 12 + maxDepth * 4.2);
    const pos = new Map();

    [...layers.keys()].sort((a, b) => a - b).forEach((d) => {
      const layer = layers.get(d).sort((a, b) => a.id.localeCompare(b.id));
      const x = (d / maxDepth - 0.5) * spanX;
      const k = layer.length;
      // Fan each layer onto a phyllotaxis-style disc in the y/z plane: even
      // spacing, no accidental rows lining up behind one another.
      layer.forEach((n, i) => {
        if (k === 1) { pos.set(n.id, new THREE.Vector3(x, 0, 0)); return; }
        const t = (i + 0.5) / k;
        const radius = 3.0 + Math.sqrt(t) * (3.2 + k * 0.95);
        const angle = i * 2.3999632 + d * 0.7;
        pos.set(n.id, new THREE.Vector3(
          x,
          Math.cos(angle) * radius,
          Math.sin(angle) * radius * 0.82,
        ));
      });
    });
    this.pos = pos;
    this.depth = depth;

    nodes.forEach((n) => this._makeNode(n, pos.get(n.id)));
    edges.forEach((e) => {
      if (pos.has(e.source) && pos.has(e.target)) this._makeEdge(e, pos);
    });

    this._adjacency = new Map(nodes.map((n) => [n.id, { in: [], out: [] }]));
    edges.forEach((e) => {
      this._adjacency.get(e.source)?.out.push(e.target);
      this._adjacency.get(e.target)?.in.push(e.source);
    });

    this.frameAll();
  }

  _makeNode(n, p) {
    const kind = n.is_kpi ? 'kpi' : n.kind;
    const color = KIND_COLOR[kind] ?? 0x7f8da8;
    const r = n.is_kpi ? 1.9 : n.actionable ? 1.32 : 1.0;

    const mat = new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: n.is_kpi ? 0.95 : 0.6,
      roughness: 0.28,
      metalness: 0.3,
      fog: false, // nodes stay crisp; only edges take the depth haze
    });
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 32, 24), mat);
    mesh.position.copy(p);
    mesh.userData = { ...n, baseColor: color, baseR: r };
    this.root.add(mesh);
    this.nodes.push(mesh);

    // Soft additive halo so nodes read against the dark background.
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({
      map: haloTexture(),
      color,
      transparent: true,
      opacity: n.is_kpi ? 0.55 : 0.3,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }));
    halo.scale.setScalar(r * (n.is_kpi ? 9 : 6.5));
    halo.position.copy(p);
    this.root.add(halo);
    mesh.userData.halo = halo;

    const label = makeLabel(n.id, n.is_kpi ? '#F0A080' : '#CFC6B8', n.is_kpi);
    label.position.copy(p).add(new THREE.Vector3(0, r + 1.15, 0));
    label.renderOrder = n.is_kpi ? 12 : n.actionable ? 11 : 10;
    this.root.add(label);
    mesh.userData.label = label;
  }

  _makeEdge(e, pos) {
    const a = pos.get(e.source);
    const b = pos.get(e.target);
    // Bow each edge slightly off-axis so parallel links stay distinguishable.
    const mid = a.clone().lerp(b, 0.5);
    const off = new THREE.Vector3().subVectors(b, a).length() * 0.12;
    mid.y += off * 0.5;
    mid.z += off * 0.35;
    const curve = new THREE.QuadraticBezierCurve3(a, mid, b);

    const conf = e.confidence;
    const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(28));
    const mat = new THREE.LineBasicMaterial({
      color: 0x7a6a5c,
      transparent: true,
      opacity: 0.1 + conf * 0.34,
    });
    const line = new THREE.Line(geo, mat);
    line.userData = { ...e, curve, baseOpacity: 0.1 + conf * 0.34 };
    this.root.add(line);
    this.edges.push(line);

    // A travelling dot makes the direction of causation self-evident.
    const dotMat = new THREE.SpriteMaterial({
      map: haloTexture(),
      color: 0xe0a07a,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const dot = new THREE.Sprite(dotMat);
    dot.scale.setScalar(1.15);
    dot.userData = { curve, phase: Math.random(), speed: 0.1 + conf * 0.2 };
    this.root.add(dot);
    line.userData.dot = dot;
  }

  /* ───────────────────────── interaction ───────────────────────── */

  select(id) {
    this.selected = id;
    const onPath = new Set();
    if (id) {
      onPath.add(id);
      const walk = (cur, dir) => {
        const nbrs = this._adjacency.get(cur)?.[dir] || [];
        nbrs.forEach((nb) => {
          if (onPath.has(nb)) return;
          onPath.add(nb);
          walk(nb, dir);
        });
      };
      walk(id, 'out');
      walk(id, 'in');
    }
    this.highlight = onPath;
    this.onSelect(id ? this.raw.nodes.find((n) => n.id === id) : null,
                  onPath.size ? [...onPath] : []);
  }

  focusNode(id) {
    const p = this.pos?.get(id);
    if (!p) return;
    const target = p.clone();
    const cam = this.camera.position.clone();
    const dir = cam.clone().sub(this.controls.target).normalize();
    const to = target.clone().add(dir.multiplyScalar(26));
    const g = window.gsap;
    if (!g) { this.camera.position.copy(to); this.controls.target.copy(target); return; }
    g.to(this.camera.position, { x: to.x, y: to.y, z: to.z, duration: 0.9, ease: 'power3.inOut' });
    g.to(this.controls.target, { x: target.x, y: target.y, z: target.z, duration: 0.9, ease: 'power3.inOut' });
  }

  frameAll() {
    // Fit to the node positions, not to the whole group. The additive halo
    // sprites and billboard labels extend several units past every node, so
    // setFromObject() reports a box far larger than the graph and the
    // camera ends up parked much too far away.
    const box = new THREE.Box3();
    this.nodes.forEach((m) => box.expandByPoint(m.position));
    if (box.isEmpty()) return;
    box.expandByScalar(2.2);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    // Fit the widest extent into the frustum, accounting for the viewport's
    // aspect: a short, wide canvas is limited by vertical field of view.
    const fov = (this.camera.fov * Math.PI) / 180;
    const aspect = Math.max(this.camera.aspect, 0.1);
    const fitH = size.y / (2 * Math.tan(fov / 2));
    const fitW = size.x / (2 * Math.tan(fov / 2) * aspect);
    const dist = Math.max(fitH, fitW) * 1.04 + size.z * 0.5;
    // Keep just enough haze for depth cueing, never enough to hide a node.
    this.scene.fog.density = 0.45 / Math.max(dist, 1);
    const g = window.gsap;
    const to = { x: center.x + dist * 0.10, y: center.y + dist * 0.20, z: center.z + dist * 0.97 };
    if (!g) {
      this.camera.position.set(to.x, to.y, to.z);
      this.controls.target.copy(center);
      return;
    }
    g.to(this.camera.position, { ...to, duration: 1.1, ease: 'power3.inOut' });
    g.to(this.controls.target, { x: center.x, y: center.y, z: center.z, duration: 1.1, ease: 'power3.inOut' });
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    if (!r.width || !r.height) return;
    this.camera.aspect = r.width / r.height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(r.width, r.height, false);
  }

  /* ───────────────────────── render ───────────────────────── */

  _loop = () => {
    if (this._disposed) return;
    requestAnimationFrame(this._loop);
    const dt = this.clock.getDelta();
    const t = this.clock.elapsedTime;

    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.nodes, false)[0];
    const newHover = hit ? hit.object : null;
    if (newHover !== this.hovered) {
      this.hovered = newHover;
      this.canvas.style.cursor = newHover ? 'pointer' : 'grab';
      this.onHover?.(newHover ? newHover.userData : null, this._mouse);
    }

    const hl = this.highlight;
    this.nodes.forEach((m) => {
      const d = m.userData;
      const active = !hl || !hl.size || hl.has(d.id);
      const isSel = d.id === this.selected;
      const isHov = m === this.hovered;

      const targetScale = (isSel ? 1.45 : isHov ? 1.25 : 1) * (active ? 1 : 0.72);
      m.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.16);

      const pulse = d.is_kpi ? 0.28 + Math.sin(t * 2.1) * 0.16 : 0;
      m.material.emissiveIntensity +=
        ((active ? (isSel || isHov ? 1.35 : 0.62) + pulse : 0.12) - m.material.emissiveIntensity) * 0.16;
      m.material.opacity = 1;

      const haloTarget = active ? (isSel ? 0.75 : d.is_kpi ? 0.5 : 0.26) : 0.05;
      d.halo.material.opacity += (haloTarget - d.halo.material.opacity) * 0.16;
      d.label.material.opacity += ((active ? 1 : 0.12) - d.label.material.opacity) * 0.16;
      d.label.lookAt(this.camera.position);
    });

    this.edges.forEach((l) => {
      const d = l.userData;
      const active = !hl || !hl.size || (hl.has(d.source) && hl.has(d.target));
      l.material.opacity += ((active ? d.baseOpacity * (hl?.size ? 2.1 : 1) : 0.02) - l.material.opacity) * 0.16;

      const dot = d.dot;
      dot.userData.phase = (dot.userData.phase + dt * dot.userData.speed) % 1;
      dot.position.copy(d.curve.getPoint(dot.userData.phase));
      const dotTarget = active ? (hl?.size ? 0.85 : 0.3) : 0.0;
      dot.material.opacity += (dotTarget - dot.material.opacity) * 0.16;
    });

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose() { this._disposed = true; }
}

/* ───────────────────────── helpers ───────────────────────── */

let _halo = null;
function haloTexture() {
  if (_halo) return _halo;
  const s = 128;
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.25, 'rgba(255,255,255,0.5)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, s, s);
  _halo = new THREE.CanvasTexture(c);
  return _halo;
}

function makeLabel(text, color, bold) {
  const pad = 14;
  const font = `${bold ? 700 : 500} 30px "JetBrains Mono", monospace`;
  const meas = document.createElement('canvas').getContext('2d');
  meas.font = font;
  const tw = Math.ceil(meas.measureText(text).width);
  const w = tw + pad * 2;
  const h = 48;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d');

  // A rounded backing plate. Labels inevitably overlap in a dense graph,
  // and plain text on text is unreadable; this keeps the topmost label
  // legible without hiding the ones behind it.
  const r = 11, y0 = 6, y1 = h - 6;
  g.beginPath();
  g.moveTo(r, y0);
  g.lineTo(w - r, y0); g.quadraticCurveTo(w, y0, w, y0 + r);
  g.lineTo(w, y1 - r); g.quadraticCurveTo(w, y1, w - r, y1);
  g.lineTo(r, y1); g.quadraticCurveTo(0, y1, 0, y1 - r);
  g.lineTo(0, y0 + r); g.quadraticCurveTo(0, y0, r, y0);
  g.closePath();
  g.fillStyle = 'rgba(17,14,12,0.86)';
  g.fill();
  g.strokeStyle = 'rgba(243,238,229,0.16)';
  g.lineWidth = 1.5;
  g.stroke();

  g.font = font;
  g.fillStyle = color;
  g.textBaseline = 'middle';
  g.fillText(text, pad, h / 2 + 1);

  const tex = new THREE.CanvasTexture(c);
  tex.minFilter = THREE.LinearFilter;
  const spr = new THREE.Sprite(new THREE.SpriteMaterial({
    map: tex, transparent: true, depthWrite: false, depthTest: false,
  }));
  const scale = 1.25;
  spr.scale.set((w / h) * scale, scale, 1);
  return spr;
}
