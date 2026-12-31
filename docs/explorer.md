# Interactive Crossing Explorer

Explore exact ellipsoidal **geodesics (orthodromes)**, **rhumb lines (loxodromes)**, and
**zero-iteration crossings** live in your browser. Everything on this page runs locally at 60 FPS
via the real `#![no_std]` Rust **`dromic-core` v1.1.0** engine compiled to WebAssembly
(`wasm32-unknown-unknown`) — no server, no approximations, and no Pyodide cold start.

- **Left — 3D Orthographic Globe:** drag to rotate the ellipsoid, zoom in/out, or click any row
  in the crossing table to focus on that crossing. Dashed faint tracks show the far hemisphere.
- **Right — Exact Ellipsoidal Mercator $(\Lambda, \psi(\phi))$:** every loxodrome becomes an
  **exact straight line** (wrapping across $\pm 180^\circ$ sheets) while every geodesic forms a
  periodic wave bounded by its Clairaut turning latitudes $\pm \phi_{\max}$ — revealing visually
  why up to **3 crossings** occur, how **tangencies** coalesce, and how **Theorem 6** resolves
  tight spirals in $O(1)$ time.

<div id="dromic-explorer" class="dex-root">
  <!-- Top toolbar: presets, ellipsoid, status -->
  <div class="dex-topbar">
    <div class="dex-topbar-group">
      <label class="dex-label" for="dex-preset">Preset</label>
      <select id="dex-preset" class="dex-select">
        <option value="trans_eq">Trans-Equatorial 3 Crossings (Segments)</option>
        <option value="tangency">Near-Tangency / Multiplicity-2 (Scrub Lat!)</option>
        <option value="spiral">Tight Rhumb Spiral — 847 Wraps, O(1) (Closest)</option>
        <option value="polar">Near-Polar Crossing (Segments)</option>
        <option value="maritime">Maritime Route: Norfolk &rarr; Southampton</option>
        <option value="orbit">Full-Orbit Enumeration (Within 45,000 km)</option>
      </select>

      <label class="dex-label" for="dex-ellipsoid">Ellipsoid</label>
      <select id="dex-ellipsoid" class="dex-select">
        <option value="wgs84">WGS84 (f = 1/298.26)</option>
        <option value="mars">Mars (f = 1/169.89)</option>
        <option value="sphere">Sphere (f = 0)</option>
        <option value="oblate">Oblate (f = +0.01)</option>
        <option value="prolate">Prolate (f = &minus;0.01)</option>
      </select>
    </div>

    <div class="dex-topbar-right">
      <span id="dex-wasm-badge" class="dex-badge dex-badge-loading">Loading dromic-core WASM&hellip;</span>
    </div>
  </div>

  <!-- Mode selector + preset narrative -->
  <div class="dex-modebar">
    <div class="dex-tabs" role="tablist" aria-label="Query Mode">
      <button type="button" class="dex-tab active" data-mode="segment">Finite Segments (0&ndash;3 hits)</button>
      <button type="button" class="dex-tab" data-mode="closest">Closest Unbounded (min |s_g|+|s_r|)</button>
      <button type="button" class="dex-tab" data-mode="within">Within Range / Forward</button>
    </div>
    <div class="dex-view-actions">
      <button type="button" id="dex-zoom-in" class="dex-btn" title="Zoom in">+</button>
      <button type="button" id="dex-zoom-out" class="dex-btn" title="Zoom out">&minus;</button>
      <button type="button" id="dex-center" class="dex-btn" title="Center globe on crossings">Auto-Center</button>
      <button type="button" id="dex-copy-py" class="dex-btn dex-btn-accent">Copy Python</button>
    </div>
  </div>

  <div id="dex-note" class="dex-note"></div>

  <!-- Synchronized dual canvases -->
  <div class="dex-canvases">
    <div class="dex-panel">
      <div class="dex-panel-hdr">
        <span><strong>3D Orthographic Globe</strong> <small>(drag to rotate)</small></span>
        <span id="dex-globe-angle" class="dex-mono-dim"></span>
      </div>
      <canvas id="dex-globe" class="dex-canvas" width="520" height="440"></canvas>
    </div>

    <div class="dex-panel">
      <div class="dex-panel-hdr">
        <span><strong>Ellipsoidal Mercator (&Lambda;, &psi;(&phi;))</strong> <small>(loxodromes = straight lines)</small></span>
        <span id="dex-merc-band" class="dex-mono-dim"></span>
      </div>
      <canvas id="dex-mercator" class="dex-canvas" width="520" height="440"></canvas>
    </div>
  </div>

  <!-- Legend bar -->
  <div class="dex-legend">
    <span><i class="dex-swatch dex-sw-geod"></i> Geodesic (orthodrome)</span>
    <span><i class="dex-swatch dex-sw-rhumb"></i> Loxodrome (rhumb line)</span>
    <span><i class="dex-swatch dex-sw-hit"></i> Exact crossing (click row to focus)</span>
    <span><i class="dex-swatch dex-sw-band"></i> Geodesic Clairaut band &plusmn;&phi;<sub>max</sub></span>
  </div>

  <!-- Live stats strip -->
  <div class="dex-stats">
    <div class="dex-stat">
      <div class="dex-stat-lbl">Crossings Found</div>
      <div id="dex-st-count" class="dex-stat-val">&mdash;</div>
    </div>
    <div class="dex-stat">
      <div class="dex-stat-lbl">Max Curve Gap (Verified)</div>
      <div id="dex-st-gap" class="dex-stat-val">&mdash;</div>
    </div>
    <div class="dex-stat">
      <div class="dex-stat-lbl">Browser WASM Solve Time</div>
      <div id="dex-st-time" class="dex-stat-val">&mdash;</div>
    </div>
    <div class="dex-stat">
      <div id="dex-st-extra-lbl" class="dex-stat-lbl">Path Summary</div>
      <div id="dex-st-extra" class="dex-stat-val">&mdash;</div>
    </div>
  </div>

  <!-- Interactive controls grid -->
  <div class="dex-controls">
    <!-- Geodesic controls -->
    <div class="dex-ctrl-card dex-card-geod">
      <div class="dex-ctrl-title"><span class="dex-dot dex-dot-geod"></span> Geodesic (Orthodrome)</div>
      <div id="dex-ctrl-geod" class="dex-sliders"></div>
    </div>

    <!-- Rhumb controls -->
    <div class="dex-ctrl-card dex-card-rhumb">
      <div class="dex-ctrl-title"><span class="dex-dot dex-dot-rhumb"></span> Loxodrome (Rhumb Line)</div>
      <div id="dex-ctrl-rhumb" class="dex-sliders"></div>
    </div>
  </div>

  <!-- Range controls (shown only in Within mode) -->
  <div id="dex-range-wrap" class="dex-ctrl-card dex-range-card" hidden>
    <div class="dex-ctrl-title">Geodesic Arc Window &amp; Enumeration Limit</div>
    <div id="dex-ctrl-range" class="dex-sliders dex-sliders-row"></div>
  </div>

  <!-- Results table -->
  <div class="dex-table-wrap">
    <table class="dex-table">
      <thead>
        <tr>
          <th>#</th>
          <th>Latitude (&deg;)</th>
          <th>Longitude (&deg;)</th>
          <th>Geodesic Arc s<sub>g</sub></th>
          <th>Rhumb Arc s<sub>r</sub></th>
          <th>Curve Gap</th>
        </tr>
      </thead>
      <tbody id="dex-hits-body">
        <tr><td colspan="6" class="dex-empty">Loading WebAssembly solver&hellip;</td></tr>
      </tbody>
    </table>
  </div>
</div>

<style>
.dex-root {
  margin-top: 1rem;
  font-size: 0.85rem;
}
.dex-topbar, .dex-modebar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  margin-bottom: 0.65rem;
}
.dex-topbar-group, .dex-topbar-right, .dex-view-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
}
.dex-label {
  font-weight: 600;
  font-size: 0.78rem;
  opacity: 0.85;
}
.dex-select {
  padding: 0.34rem 0.55rem;
  border-radius: 6px;
  border: 1px solid var(--md-default-fg-color--lightest, #334155);
  background: var(--md-code-bg-color, #0f172a);
  color: var(--md-default-fg-color, #e2e8f0);
  font-size: 0.8rem;
  max-width: 100%;
}
.dex-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.25rem 0.65rem;
  border-radius: 999px;
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.72rem;
  font-weight: 600;
}
.dex-badge-loading {
  background: rgba(245, 158, 11, 0.14);
  color: #f59e0b;
  border: 1px solid rgba(245, 158, 11, 0.35);
}
.dex-badge-ready {
  background: rgba(16, 185, 129, 0.14);
  color: #10b981;
  border: 1px solid rgba(16, 185, 129, 0.35);
}
.dex-badge-err {
  background: rgba(239, 68, 68, 0.14);
  color: #ef4444;
  border: 1px solid rgba(239, 68, 68, 0.35);
}
.dex-tabs {
  display: inline-flex;
  flex-wrap: wrap;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--md-default-fg-color--lightest, #334155);
}
.dex-tab {
  border: 0;
  padding: 0.36rem 0.7rem;
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
  background: var(--md-code-bg-color, #1e293b);
  color: var(--md-default-fg-color--light, #94a3b8);
  transition: background 0.15s, color 0.15s;
}
.dex-tab + .dex-tab {
  border-left: 1px solid var(--md-default-fg-color--lightest, #334155);
}
.dex-tab.active {
  background: #0284c7;
  color: #ffffff;
}
.dex-btn {
  padding: 0.32rem 0.65rem;
  border-radius: 6px;
  border: 1px solid var(--md-default-fg-color--lightest, #334155);
  background: var(--md-code-bg-color, #1e293b);
  color: var(--md-default-fg-color, #e2e8f0);
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
}
.dex-btn:hover {
  border-color: #38bdf8;
}
.dex-btn-accent {
  background: rgba(56, 189, 248, 0.14);
  border-color: rgba(56, 189, 248, 0.45);
  color: #0284c7;
}
[data-md-color-scheme="slate"] .dex-btn-accent {
  color: #38bdf8;
}
.dex-note {
  margin-bottom: 0.75rem;
  padding: 0.5rem 0.75rem;
  border-radius: 6px;
  border-left: 3px solid #38bdf8;
  background: var(--md-code-bg-color, rgba(15, 23, 42, 0.5));
  font-size: 0.79rem;
  line-height: 1.45;
}
.dex-canvases {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem;
}
@media (max-width: 820px) {
  .dex-canvases {
    grid-template-columns: 1fr;
  }
}
.dex-panel {
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid #1e3252;
  background: #070e1c;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
}
.dex-panel-hdr {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.42rem 0.7rem;
  background: #0b1528;
  border-bottom: 1px solid #172a47;
  color: #e2e8f0;
  font-size: 0.76rem;
}
.dex-panel-hdr small {
  color: #94a3b8;
  font-weight: 400;
}
.dex-mono-dim {
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.7rem;
  color: #94a3b8;
}
.dex-canvas {
  display: block;
  width: 100%;
  height: auto;
  aspect-ratio: 520 / 440;
  background: #070e1c;
  touch-action: none;
}
#dex-globe {
  cursor: grab;
}
#dex-globe:active {
  cursor: grabbing;
}
.dex-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  justify-content: center;
  margin: 0.55rem 0 0.75rem;
  font-size: 0.75rem;
  opacity: 0.9;
}
.dex-swatch {
  display: inline-block;
  width: 14px;
  height: 3.5px;
  vertical-align: middle;
  margin-right: 0.35rem;
  border-radius: 2px;
}
.dex-sw-geod { background: #38bdf8; }
.dex-sw-rhumb { background: #f59e0b; }
.dex-sw-hit {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #ffffff;
  border: 2px solid #10b981;
}
.dex-sw-band {
  background: repeating-linear-gradient(90deg, #94a3b8 0 4px, transparent 4px 7px);
}
.dex-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.6rem;
  margin-bottom: 0.8rem;
}
@media (max-width: 720px) {
  .dex-stats {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.dex-stat {
  padding: 0.55rem 0.7rem;
  border-radius: 8px;
  border: 1px solid var(--md-default-fg-color--lightest, #263449);
  background: var(--md-code-bg-color, #0f172a);
}
.dex-stat-lbl {
  font-size: 0.7rem;
  opacity: 0.72;
  margin-bottom: 0.15rem;
}
.dex-stat-val {
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.92rem;
  font-weight: 700;
}
.dex-controls {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem;
  margin-bottom: 0.75rem;
}
@media (max-width: 760px) {
  .dex-controls {
    grid-template-columns: 1fr;
  }
}
.dex-ctrl-card {
  padding: 0.65rem 0.8rem;
  border-radius: 8px;
  border: 1px solid var(--md-default-fg-color--lightest, #263449);
  background: var(--md-code-bg-color, #0f172a);
}
.dex-card-geod { border-top: 3px solid #38bdf8; }
.dex-card-rhumb { border-top: 3px solid #f59e0b; }
.dex-range-card { margin-bottom: 0.75rem; border-top: 3px solid #10b981; }
.dex-ctrl-title {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-weight: 700;
  font-size: 0.8rem;
  margin-bottom: 0.5rem;
}
.dex-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  display: inline-block;
}
.dex-dot-geod { background: #38bdf8; }
.dex-dot-rhumb { background: #f59e0b; }
.dex-sliders {
  display: grid;
  gap: 0.35rem;
}
.dex-sliders-row {
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
}
@media (max-width: 720px) {
  .dex-sliders-row {
    grid-template-columns: 1fr;
  }
}
.dex-row {
  display: grid;
  grid-template-columns: 82px 1fr 78px;
  align-items: center;
  gap: 0.45rem;
}
.dex-row label {
  font-size: 0.74rem;
  font-family: var(--md-code-font-family, monospace);
  opacity: 0.88;
}
.dex-row input[type="range"] {
  width: 100%;
  margin: 0;
  accent-color: #38bdf8;
}
.dex-card-rhumb .dex-row input[type="range"] {
  accent-color: #f59e0b;
}
.dex-row input[type="number"] {
  width: 100%;
  padding: 0.18rem 0.3rem;
  border-radius: 4px;
  border: 1px solid var(--md-default-fg-color--lightest, #334155);
  background: var(--md-default-bg-color, #070e1c);
  color: var(--md-default-fg-color, #e2e8f0);
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.74rem;
  text-align: right;
}
.dex-table-wrap {
  overflow-x: auto;
  border-radius: 8px;
  border: 1px solid var(--md-default-fg-color--lightest, #263449);
}
.dex-table {
  width: 100%;
  border-collapse: collapse;
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.76rem;
}
.dex-table th, .dex-table td {
  padding: 0.42rem 0.6rem;
  text-align: right;
  border-bottom: 1px solid var(--md-default-fg-color--lightest, #1e293b);
}
.dex-table th:first-child, .dex-table td:first-child {
  text-align: center;
}
.dex-table th {
  font-family: var(--md-text-font-family, sans-serif);
  font-weight: 700;
  font-size: 0.73rem;
  background: var(--md-code-bg-color, #0f172a);
}
.dex-table tbody tr.dex-hit-row {
  cursor: pointer;
}
.dex-table tbody tr.dex-hit-row:hover {
  background: rgba(56, 189, 248, 0.10);
}
.dex-table tbody tr.dex-hit-row.selected {
  background: rgba(16, 185, 129, 0.16);
}
.dex-empty {
  text-align: center !important;
  opacity: 0.7;
  padding: 0.85rem !important;
}
</style>

<script>
(function () {
  const ELLIPSOIDS = {
    wgs84:   { name: "WGS84",   a: 6378137.0,        f: 1.0 / 298.257223563,       py: "dromic.WGS84" },
    mars:    { name: "Mars",    a: 3396190.0,        f: 1.0 / 169.8944472236118,   py: "dromic.MARS" },
    sphere:  { name: "Sphere",  a: 6371008.77141506, f: 0.0,                       py: "dromic.Ellipsoid(6371008.77141506, 0.0)" },
    oblate:  { name: "Oblate",  a: 6378137.0,        f: 0.01,                      py: "dromic.Ellipsoid(6378137.0, 0.01)" },
    prolate: { name: "Prolate", a: 6378137.0,        f: -0.01,                     py: "dromic.Ellipsoid(6378137.0, -0.01)" },
  };

  const PRESETS = {
    trans_eq: {
      mode: "segment",
      ellipsoid: "wgs84",
      note: "Classic trans-equatorial S-curve (Paper Fig. 1 & Quickstart): a straight line in Mercator cuts the geodesic S-wave 3 times across the equator.",
      seg: { gla1: -45, glo1: -70, gla2: 45, glo2: 70, rla1: -50, rlo1: -70, rla2: 50, rlo2: 70 },
      unb: { gla: -45, glo: -70, gazi: 44.8, rla: -50, rlo: -70, razi: 49.0 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 6, lon: 0, zoom: 1.0 },
    },
    tangency: {
      mode: "within",
      ellipsoid: "wgs84",
      note: "Multiplicity-2 tangency experiment (Proposition 3): drag Rhumb Lat from 44.0\u00B0 toward 45.0\u00B0 (the geodesic\u2019s Clairaut turning latitude) and watch the two crossings coalesce and vanish.",
      seg: { gla1: 0, glo1: 0, gla2: 45, glo2: 90, rla1: 44.5, rlo1: 20, rla2: 44.5, rlo2: 160 },
      unb: { gla: 0, glo: 0, gazi: 45, rla: 44.5, rlo: 0, razi: 90 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 40, lon: 90, zoom: 1.15 },
    },
    spiral: {
      mode: "closest",
      ellipsoid: "wgs84",
      note: "Tight rhumb spiral (Theorem 6): the loxodrome wraps ~847 times (31.36 million km) before entering the geodesic\u2019s [\u221220\u00B0, +20\u00B0] Clairaut band. The first-integer rule solves it in O(1) time without stepping through wraps.",
      seg: { gla1: 0, glo1: 0, gla2: 20, glo2: 90, rla1: 25, rlo1: 0, rla2: 19, rlo2: 90 },
      unb: { gla: 0, glo: 0, gazi: 70, rla: 25, rlo: 0, razi: 90.001 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 20, lon: 88, zoom: 1.05 },
    },
    polar: {
      mode: "segment",
      ellipsoid: "wgs84",
      note: "Near-polar geometry: the geodesic arcs across the Arctic within ~0.1\u00B0 of the North Pole while cutting a high-latitude rhumb line at 88.8\u00B0N.",
      seg: { gla1: 30, glo1: 0, gla2: 30, glo2: 179.8, rla1: 88.8, rlo1: -90, rla2: 88.8, rlo2: 90 },
      unb: { gla: 30, glo: 0, gazi: 0.1, rla: 88.8, rlo: -90, razi: 90 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 76, lon: 85, zoom: 1.25 },
    },
    maritime: {
      mode: "segment",
      ellipsoid: "wgs84",
      note: "Trans-Atlantic route comparison (Norfolk, VA \u2192 Southampton, UK): constant-compass rhumb line vs. shortest-path WGS84 geodesic, sharing endpoints with exact distance saved.",
      seg: { gla1: 36.85, glo1: -76.29, gla2: 50.80, glo2: -1.09, rla1: 36.85, rlo1: -76.29, rla2: 50.80, rlo2: -1.09 },
      unb: { gla: 36.85, glo: -76.29, gazi: 51.3, rla: 36.85, rlo: -76.29, razi: 75.0 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 44, lon: -38, zoom: 1.35 },
    },
    orbit: {
      mode: "within",
      ellipsoid: "wgs84",
      note: "Full-orbit enumeration: finds all crossings along 45,000 km of the geodesic in ascending arc-length order, each verified independently to nanometer precision.",
      seg: { gla1: 0, glo1: 0, gla2: 45, glo2: 90, rla1: 10, rlo1: -90, rla2: 10, rlo2: 90 },
      unb: { gla: 0, glo: 0, gazi: 45, rla: 10, rlo: 0, razi: 82 },
      range: { sMinKm: 0, sMaxKm: 45000, maxHits: 16 },
      view: { lat: 18, lon: 45, zoom: 1.0 },
    },
  };

  function getWasm() {
    if (!window.__dromicWasmPromise) {
      window.__dromicWasmPromise = (async () => {
        const candidates = [
          new URL("../assets/dromic_wasm.wasm", window.location.href).href,
          new URL("./assets/dromic_wasm.wasm", window.location.href).href,
        ];
        let resp = null;
        for (const url of candidates) {
          try {
            const r = await fetch(url);
            if (r.ok) {
              resp = r;
              break;
            }
          } catch (_) {
            // Try next candidate
          }
        }
        if (!resp) {
          throw new Error("Could not load assets/dromic_wasm.wasm");
        }
        const bytes = await resp.arrayBuffer();
        const { instance } = await WebAssembly.instantiate(bytes, {});
        const ex = instance.exports;
        const ptr = ex.dromic_buf_ptr();
        return {
          ex,
          byteLength: bytes.byteLength,
          readF64(n) {
            return new Float64Array(ex.memory.buffer, ptr, n).slice();
          },
        };
      })();
    }
    return window.__dromicWasmPromise;
  }

  function isometricLat(latDeg, f) {
    const cLat = Math.max(-84.5, Math.min(84.5, latDeg));
    const phi = (cLat * Math.PI) / 180.0;
    const s = Math.sin(phi);
    const c = Math.cos(phi);
    let psi = Math.asinh(s / c);
    const e2 = f * (2.0 - f);
    if (e2 > 0.0) {
      const e = Math.sqrt(e2);
      psi -= e * Math.atanh(e * s);
    } else if (e2 < 0.0) {
      const et = Math.sqrt(-e2);
      psi += et * Math.atan(et * s);
    }
    return psi;
  }

  function clairautMaxLatDeg(lat1Deg, azi1Deg, f) {
    const phi1 = (Math.max(-89.9999, Math.min(89.9999, lat1Deg)) * Math.PI) / 180.0;
    const beta1 = Math.atan((1.0 - f) * Math.tan(phi1));
    const salp0 = Math.abs(Math.cos(beta1) * Math.sin((azi1Deg * Math.PI) / 180.0));
    const betaMax = Math.acos(Math.min(1.0, salp0));
    const phiMax = Math.atan(Math.tan(betaMax) / (1.0 - f));
    return (phiMax * 180.0) / Math.PI;
  }

  function fmtDist(m) {
    if (!Number.isFinite(m)) return "NaN";
    const abs = Math.abs(m);
    if (abs >= 1e9) return (m / 1e6).toLocaleString(undefined, { maximumFractionDigits: 1 }) + " Mm";
    if (abs >= 1e3) return (m / 1e3).toLocaleString(undefined, { maximumFractionDigits: 2 }) + " km";
    return m.toFixed(2) + " m";
  }

  function fmtDeg(d) {
    if (!Number.isFinite(d)) return "NaN";
    return (Math.abs(d) < 5e-7 ? 0.0 : d).toFixed(6);
  }

  function benchCall(fn) {
    const t0 = performance.now();
    let res = fn();
    let iters = 1;
    while (iters < 3000 && performance.now() - t0 < 3.5) {
      res = fn();
      iters++;
    }
    const elapsedUs = ((performance.now() - t0) * 1000.0) / iters;
    return { res, us: elapsedUs };
  }

  function fmtGap(m) {
    if (!Number.isFinite(m)) return "\u2014";
    const nm = m * 1e9;
    if (nm < 1000) return nm.toFixed(2) + " nm";
    if (nm < 1e6) return (nm / 1e3).toFixed(2) + " \u00B5m";
    return (m * 1e3).toFixed(3) + " mm";
  }

  function initExplorer() {
    const root = document.getElementById("dromic-explorer");
    if (!root || root.dataset.bound === "1") return;
    root.dataset.bound = "1";

    const presetEl = document.getElementById("dex-preset");
    const ellEl = document.getElementById("dex-ellipsoid");
    const badgeEl = document.getElementById("dex-wasm-badge");
    const noteEl = document.getElementById("dex-note");
    const globeCanvas = document.getElementById("dex-globe");
    const mercCanvas = document.getElementById("dex-mercator");
    const globeAngleEl = document.getElementById("dex-globe-angle");
    const mercBandEl = document.getElementById("dex-merc-band");
    const geodCtrlEl = document.getElementById("dex-ctrl-geod");
    const rhumbCtrlEl = document.getElementById("dex-ctrl-rhumb");
    const rangeWrapEl = document.getElementById("dex-range-wrap");
    const rangeCtrlEl = document.getElementById("dex-ctrl-range");
    const hitsBodyEl = document.getElementById("dex-hits-body");
    const stCountEl = document.getElementById("dex-st-count");
    const stGapEl = document.getElementById("dex-st-gap");
    const stTimeEl = document.getElementById("dex-st-time");
    const stExtraLblEl = document.getElementById("dex-st-extra-lbl");
    const stExtraEl = document.getElementById("dex-st-extra");
    const copyBtn = document.getElementById("dex-copy-py");
    const tabBtns = Array.from(root.querySelectorAll(".dex-tab"));

    let wasm = null;
    let state = {
      presetKey: "trans_eq",
      mode: "segment",
      ellKey: "wgs84",
      seg: { ...PRESETS.trans_eq.seg },
      unb: { ...PRESETS.trans_eq.unb },
      range: { ...PRESETS.trans_eq.range },
      view: { ...PRESETS.trans_eq.view },
      selectedHit: -1,
      lastResult: null,
    };

    function buildSliders(container, specs, targetObj) {
      container.innerHTML = "";
      for (const sp of specs) {
        const row = document.createElement("div");
        row.className = "dex-row";
        const lbl = document.createElement("label");
        lbl.textContent = sp.label;
        const rng = document.createElement("input");
        rng.type = "range";
        rng.min = String(sp.min);
        rng.max = String(sp.max);
        rng.step = String(sp.step);
        rng.value = String(targetObj[sp.key]);
        const num = document.createElement("input");
        num.type = "number";
        num.min = String(sp.min);
        num.max = String(sp.max);
        num.step = String(sp.numStep || sp.step);
        num.value = String(targetObj[sp.key]);

        const sync = (val) => {
          const v = Number(val);
          if (!Number.isFinite(v)) return;
          const clamped = Math.max(sp.min, Math.min(sp.max, v));
          targetObj[sp.key] = clamped;
          rng.value = String(clamped);
          num.value = String(clamped);
          state.selectedHit = -1;
          recomputeAndDraw();
        };
        rng.addEventListener("input", () => sync(rng.value));
        num.addEventListener("change", () => sync(num.value));
        row.append(lbl, rng, num);
        container.appendChild(row);
      }
    }

    function rebuildControls() {
      for (const b of tabBtns) {
        b.classList.toggle("active", b.dataset.mode === state.mode);
      }
      if (state.mode === "segment") {
        rangeWrapEl.hidden = true;
        buildSliders(geodCtrlEl, [
          { key: "gla1", label: "lat1 (\u00B0)", min: -89.5, max: 89.5, step: 0.5, numStep: 0.01 },
          { key: "glo1", label: "lon1 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
          { key: "gla2", label: "lat2 (\u00B0)", min: -89.5, max: 89.5, step: 0.5, numStep: 0.01 },
          { key: "glo2", label: "lon2 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
        ], state.seg);
        buildSliders(rhumbCtrlEl, [
          { key: "rla1", label: "lat1 (\u00B0)", min: -89.5, max: 89.5, step: 0.5, numStep: 0.01 },
          { key: "rlo1", label: "lon1 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
          { key: "rla2", label: "lat2 (\u00B0)", min: -89.5, max: 89.5, step: 0.5, numStep: 0.01 },
          { key: "rlo2", label: "lon2 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
        ], state.seg);
      } else {
        rangeWrapEl.hidden = state.mode !== "within";
        buildSliders(geodCtrlEl, [
          { key: "gla",  label: "lat_g (\u00B0)", min: -89.5, max: 89.5, step: 0.5, numStep: 0.01 },
          { key: "glo",  label: "lon_g (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
          { key: "gazi", label: "azi_g (\u00B0)", min: 0, max: 359.9, step: 0.5, numStep: 0.01 },
        ], state.unb);
        buildSliders(rhumbCtrlEl, [
          { key: "rla",  label: "lat_r (\u00B0)", min: -89.5, max: 89.5, step: 0.1, numStep: 0.001 },
          { key: "rlo",  label: "lon_r (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
          { key: "razi", label: "azi_r (\u00B0)", min: 0, max: 359.999, step: 0.1, numStep: 0.001 },
        ], state.unb);
        if (state.mode === "within") {
          buildSliders(rangeCtrlEl, [
            { key: "sMinKm", label: "s_min (km)", min: -40000, max: 40000, step: 500, numStep: 10 },
            { key: "sMaxKm", label: "s_max (km)", min: 1000, max: 60000, step: 500, numStep: 10 },
            { key: "maxHits", label: "max hits", min: 1, max: 40, step: 1, numStep: 1 },
          ], state.range);
        }
      }
    }

    function applyPreset(key) {
      const p = PRESETS[key] || PRESETS.trans_eq;
      state.presetKey = key;
      state.mode = p.mode;
      state.ellKey = p.ellipsoid;
      ellEl.value = p.ellipsoid;
      state.seg = { ...p.seg };
      state.unb = { ...p.unb };
      state.range = { ...p.range };
      state.view = { ...p.view };
      state.selectedHit = -1;
      noteEl.textContent = p.note;
      rebuildControls();
      recomputeAndDraw();
    }

    function samplePoints(fn, a, f, lat, lon, azi, s0, s1, n) {
      const count = fn(a, f, lat, lon, azi, s0, s1, n);
      const raw = wasm.readF64(count * 2);
      const pts = new Array(count);
      for (let i = 0; i < count; i++) {
        pts[i] = [raw[2 * i], raw[2 * i + 1]];
      }
      return pts;
    }

    function recompute() {
      if (!wasm) return null;
      const ell = ELLIPSOIDS[state.ellKey];
      const { a, f } = ell;
      const ex = wasm.ex;
      const scale = a / 6378137.0;

      const hits = [];
      let geodMain = [];
      let geodExt = [];
      let rhumbMain = [];
      let rhumbExt = [];
      let endpoints = [];
      let phiMaxDeg = 90;
      let extraLbl = "Path Summary";
      let extraVal = "\u2014";
      let spiralCallout = "";
      let solveUs = 0;

      if (state.mode === "segment") {
        const s = state.seg;
        const timed = benchCall(() =>
          ex.dromic_geodesic_rhumb_segment_intersections(
            a, f, s.gla1, s.glo1, s.gla2, s.glo2, s.rla1, s.rlo1, s.rla2, s.rlo2
          )
        );
        const n = timed.res;
        solveUs = timed.us;
        const rawHits = wasm.readF64(n * 5);
        for (let i = 0; i < n; i++) {
          hits.push({
            lat: rawHits[5 * i], lon: rawHits[5 * i + 1],
            sg: rawHits[5 * i + 2], sr: rawHits[5 * i + 3], gap: rawHits[5 * i + 4],
          });
        }

        ex.dromic_geodesic_inverse(a, f, s.gla1, s.glo1, s.gla2, s.glo2);
        const gInv = wasm.readF64(3);
        const gAzi = gInv[0], gDist = gInv[2];
        ex.dromic_rhumb_inverse(a, f, s.rla1, s.rlo1, s.rla2, s.rlo2);
        const rInv = wasm.readF64(2);
        const rAzi = rInv[0], rDist = rInv[1];

        phiMaxDeg = clairautMaxLatDeg(s.gla1, gAzi, f);
        const orbitPad = 14e6 * scale;
        if (Number.isFinite(gDist)) {
          geodMain = samplePoints(ex.dromic_sample_geodesic, a, f, s.gla1, s.glo1, gAzi, 0, gDist, 280);
          geodExt = samplePoints(ex.dromic_sample_geodesic, a, f, s.gla1, s.glo1, gAzi, -orbitPad, gDist + orbitPad, 360);
        }
        if (Number.isFinite(rDist)) {
          rhumbMain = samplePoints(ex.dromic_sample_rhumb, a, f, s.rla1, s.rlo1, rAzi, 0, rDist, 280);
          const rPad = Math.min(8e6 * scale, Math.max(2e6 * scale, rDist * 0.5));
          rhumbExt = samplePoints(ex.dromic_sample_rhumb, a, f, s.rla1, s.rlo1, rAzi, -rPad, rDist + rPad, 240);
        }
        endpoints = [
          { lat: s.gla1, lon: s.glo1, col: "#38bdf8" },
          { lat: s.gla2, lon: s.glo2, col: "#38bdf8" },
          { lat: s.rla1, lon: s.rlo1, col: "#f59e0b" },
          { lat: s.rla2, lon: s.rlo2, col: "#f59e0b" },
        ];
        if (
          Math.abs(s.gla1 - s.rla1) < 1e-6 && Math.abs(s.glo1 - s.rlo1) < 1e-6 &&
          Math.abs(s.gla2 - s.rla2) < 1e-6 && Math.abs(s.glo2 - s.rlo2) < 1e-6
        ) {
          extraLbl = "Great-Circle Savings";
          extraVal = fmtDist(rDist - gDist) + " (" + (((rDist - gDist) / rDist) * 100).toFixed(2) + "%)";
        } else {
          extraLbl = "Geod / Rhumb Length";
          extraVal = fmtDist(gDist) + " / " + fmtDist(rDist);
        }
      } else if (state.mode === "closest") {
        const u = state.unb;
        const timed = benchCall(() =>
          ex.dromic_geodesic_rhumb_intersect(a, f, u.gla, u.glo, u.gazi, u.rla, u.rlo, u.razi)
        );
        const found = timed.res;
        solveUs = timed.us;
        if (found) {
          const h = wasm.readF64(5);
          hits.push({ lat: h[0], lon: h[1], sg: h[2], sr: h[3], gap: h[4] });
        }

        phiMaxDeg = clairautMaxLatDeg(u.gla, u.gazi, f);
        const halfOrbit = 20.5e6 * scale;
        const sgMid = hits.length ? hits[0].sg : 0;
        geodMain = samplePoints(ex.dromic_sample_geodesic, a, f, u.gla, u.glo, u.gazi, sgMid - halfOrbit, sgMid + halfOrbit, 440);

        const circ = 2.0 * Math.PI * a;
        if (hits.length && Math.abs(hits[0].sr) > 3.5 * circ) {
          const sr = hits[0].sr;
          const wraps = Math.round(Math.abs(sr) / (circ * Math.cos((hits[0].lat * Math.PI) / 180)));
          spiralCallout = "~" + wraps.toLocaleString() + " spiral wraps \u00B7 O(1) Theorem 6";
          const localSpan = 1.8 * circ;
          rhumbExt = samplePoints(ex.dromic_sample_rhumb, a, f, u.rla, u.rlo, u.razi, 0, Math.sign(sr) * 1.5 * circ, 320);
          rhumbMain = samplePoints(ex.dromic_sample_rhumb, a, f, u.rla, u.rlo, u.razi, sr - localSpan, sr + localSpan * 0.6, 520);
        } else {
          const srEnd = hits.length ? hits[0].sr : 15e6 * scale;
          const lo = Math.min(0, srEnd) - 5e6 * scale;
          const hi = Math.max(0, srEnd) + 5e6 * scale;
          rhumbMain = samplePoints(ex.dromic_sample_rhumb, a, f, u.rla, u.rlo, u.razi, lo, hi, 480);
        }
        endpoints = [
          { lat: u.gla, lon: u.glo, col: "#38bdf8" },
          { lat: u.rla, lon: u.rlo, col: "#f59e0b" },
        ];
        extraLbl = "Optimal J = |s_g| + |s_r|";
        extraVal = hits.length ? fmtDist(Math.abs(hits[0].sg) + Math.abs(hits[0].sr)) : "No crossing";
      } else {
        const u = state.unb;
        const r = state.range;
        const sMin = r.sMinKm * 1000.0;
        const sMax = Math.max(sMin + 1000.0, r.sMaxKm * 1000.0);
        const timed = benchCall(() =>
          ex.dromic_geodesic_rhumb_intersections_within(
            a, f, u.gla, u.glo, u.gazi, u.rla, u.rlo, u.razi, sMin, sMax, r.maxHits
          )
        );
        const n = timed.res;
        solveUs = timed.us;
        const rawHits = wasm.readF64(n * 5);
        for (let i = 0; i < n; i++) {
          hits.push({
            lat: rawHits[5 * i], lon: rawHits[5 * i + 1],
            sg: rawHits[5 * i + 2], sr: rawHits[5 * i + 3], gap: rawHits[5 * i + 4],
          });
        }
        phiMaxDeg = clairautMaxLatDeg(u.gla, u.gazi, f);
        geodMain = samplePoints(ex.dromic_sample_geodesic, a, f, u.gla, u.glo, u.gazi, sMin, sMax, 520);
        const circ = 2.0 * Math.PI * a;
        let rLo = -1.2 * circ, rHi = 1.2 * circ;
        if (hits.length) {
          const srs = hits.map((h) => h.sr);
          const minSr = Math.min(0, ...srs);
          const maxSr = Math.max(0, ...srs);
          if (maxSr - minSr <= 5 * circ) {
            rLo = minSr - 0.4 * circ;
            rHi = maxSr + 0.4 * circ;
          } else {
            rLo = srs[0] - 1.2 * circ;
            rHi = srs[0] + 1.2 * circ;
          }
        }
        rhumbMain = samplePoints(ex.dromic_sample_rhumb, a, f, u.rla, u.rlo, u.razi, rLo, rHi, 560);
        endpoints = [
          { lat: u.gla, lon: u.glo, col: "#38bdf8" },
          { lat: u.rla, lon: u.rlo, col: "#f59e0b" },
        ];
        extraLbl = "Arc Window";
        extraVal = fmtDist(sMin) + " \u2192 " + fmtDist(sMax);
      }

      return {
        ell, hits, geodMain, geodExt, rhumbMain, rhumbExt, endpoints,
        phiMaxDeg, extraLbl, extraVal, spiralCallout, solveUs,
      };
    }

    function setupCanvas(canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = canvas.clientWidth || 520;
      const cssH = Math.round(cssW * (440 / 520));
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, w: cssW, h: cssH };
    }

    function drawGlobe(res) {
      const { ctx, w, h } = setupCanvas(globeCanvas);
      ctx.fillStyle = "#070e1c";
      ctx.fillRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.51;
      const R = Math.min(w, h) * 0.415 * state.view.zoom;
      const lat0 = (state.view.lat * Math.PI) / 180.0;
      const lon0 = (state.view.lon * Math.PI) / 180.0;
      const sin0 = Math.sin(lat0), cos0 = Math.cos(lat0);

      globeAngleEl.textContent =
        "center " + state.view.lat.toFixed(1) + "\u00B0, " + state.view.lon.toFixed(1) + "\u00B0";

      const project = (latDeg, lonDeg) => {
        const la = (latDeg * Math.PI) / 180.0;
        const dl = (lonDeg * Math.PI) / 180.0 - lon0;
        const sla = Math.sin(la), cla = Math.cos(la);
        const sdl = Math.sin(dl), cdl = Math.cos(dl);
        return [
          cx + R * (cla * sdl),
          cy - R * (cos0 * sla - sin0 * cla * cdl),
          sin0 * sla + cos0 * cla * cdl,
        ];
      };

      // Subtle atmospheric halo
      const halo = ctx.createRadialGradient(cx, cy, R * 0.85, cx, cy, R * 1.16);
      halo.addColorStop(0, "rgba(56, 189, 248, 0.16)");
      halo.addColorStop(1, "rgba(7, 14, 28, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 1.16, 0, Math.PI * 2);
      ctx.fill();

      // Sphere shading
      const sph = ctx.createRadialGradient(cx - R * 0.28, cy - R * 0.30, R * 0.08, cx, cy, R);
      sph.addColorStop(0, "#19335c");
      sph.addColorStop(0.58, "#0c1b36");
      sph.addColorStop(1, "#050b18");
      ctx.fillStyle = sph;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.clip();

      const drawPolyline = (pts, front, style, width, dash) => {
        if (!pts || pts.length < 2) return;
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        ctx.setLineDash(dash || []);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        let open = false;
        let prevX = 0, prevY = 0;
        ctx.beginPath();
        for (let i = 0; i < pts.length; i++) {
          const [x, y, z] = project(pts[i][0], pts[i][1]);
          const vis = front ? z >= -0.015 : z < 0.015;
          if (vis && (!open || Math.hypot(x - prevX, y - prevY) < R * 0.45)) {
            if (!open) { ctx.moveTo(x, y); open = true; }
            else { ctx.lineTo(x, y); }
          } else {
            open = false;
          }
          prevX = x; prevY = y;
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };

      // Graticule (parallels & meridians)
      for (let lat = -75; lat <= 75; lat += 15) {
        const pts = [];
        for (let lon = -180; lon <= 180; lon += 4) pts.push([lat, lon]);
        if (lat === 0) {
          drawPolyline(pts, true, "rgba(100, 148, 210, 0.72)", 1.25, [5, 4]);
        } else {
          drawPolyline(pts, true, "rgba(44, 76, 122, 0.45)", 0.8);
        }
      }
      for (let lon = -180; lon < 180; lon += 15) {
        const pts = [];
        for (let lat = -88; lat <= 88; lat += 3) pts.push([lat, lon]);
        drawPolyline(pts, true, lon === 0 ? "rgba(86, 128, 186, 0.55)" : "rgba(44, 76, 122, 0.42)", lon === 0 ? 1.0 : 0.8);
      }

      // Back-hemisphere curves (faint translucent dashed)
      drawPolyline(res.geodExt, false, "rgba(56, 189, 248, 0.10)", 1.3, [4, 5]);
      drawPolyline(res.rhumbExt, false, "rgba(245, 158, 11, 0.10)", 1.3, [4, 5]);
      drawPolyline(res.geodMain, false, "rgba(56, 189, 248, 0.18)", 1.8, [4, 5]);
      drawPolyline(res.rhumbMain, false, "rgba(245, 158, 11, 0.18)", 1.8, [4, 5]);

      // Front-hemisphere faint continuations
      drawPolyline(res.geodExt, true, "rgba(56, 189, 248, 0.28)", 1.5, [6, 5]);
      drawPolyline(res.rhumbExt, true, "rgba(245, 158, 11, 0.28)", 1.5, [6, 5]);

      // Front-hemisphere active curves with subtle glow
      drawPolyline(res.geodMain, true, "rgba(56, 189, 248, 0.26)", 7.0);
      drawPolyline(res.geodMain, true, "#38bdf8", 2.8);
      drawPolyline(res.rhumbMain, true, "rgba(245, 158, 11, 0.26)", 7.0);
      drawPolyline(res.rhumbMain, true, "#f59e0b", 2.8);

      // Pole labels if visible
      ctx.font = "600 10px monospace";
      ctx.textAlign = "center";
      for (const [pLat, txt] of [[90, "N"], [-90, "S"]]) {
        const [px, py, pz] = project(pLat, 0);
        if (pz > 0.05) {
          ctx.fillStyle = "rgba(148, 163, 184, 0.85)";
          ctx.fillText(txt, px, py + 3);
        }
      }

      // Endpoints
      for (const ep of res.endpoints) {
        const [px, py, pz] = project(ep.lat, ep.lon);
        if (pz >= -0.02) {
          ctx.fillStyle = ep.col;
          ctx.strokeStyle = "#070e1c";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(px, py, 3.6, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      // Intersections
      res.hits.forEach((hit, idx) => {
        const [px, py, pz] = project(hit.lat, hit.lon);
        const sel = idx === state.selectedHit;
        if (pz >= -0.02) {
          ctx.fillStyle = sel ? "rgba(52, 211, 153, 0.36)" : "rgba(52, 211, 153, 0.20)";
          ctx.beginPath();
          ctx.arc(px, py, sel ? 15 : 10.5, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = "#10b981";
          ctx.lineWidth = sel ? 2.6 : 2.0;
          ctx.beginPath();
          ctx.arc(px, py, sel ? 5.2 : 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#f8fafc";
          ctx.font = "700 10px monospace";
          ctx.textAlign = "left";
          ctx.fillText(String(idx + 1), px + 7.5, py - 6.5);
        } else {
          // Far-side faint ring
          ctx.strokeStyle = "rgba(16, 185, 129, 0.32)";
          ctx.lineWidth = 1.3;
          ctx.setLineDash([2, 2]);
          ctx.beginPath();
          ctx.arc(px, py, 4.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      });

      ctx.restore();

      // Globe rim
      ctx.strokeStyle = "rgba(59, 103, 158, 0.78)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.stroke();

      if (res.spiralCallout) {
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
        ctx.strokeStyle = "rgba(245, 158, 11, 0.55)";
        ctx.lineWidth = 1;
        const bw = 242, bh = 22, bx = (w - bw) * 0.5, by = h - 30;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 6);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fbbf24";
        ctx.font = "600 10.5px monospace";
        ctx.textAlign = "center";
        ctx.fillText(res.spiralCallout, w * 0.5, by + 14.5);
      }
    }

    function drawMercator(res) {
      const { ctx, w, h } = setupCanvas(mercCanvas);
      ctx.fillStyle = "#070e1c";
      ctx.fillRect(0, 0, w, h);

      const pad = { l: 42, r: 16, t: 18, b: 28 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      const f = res.ell.f;
      const psiLim = isometricLat(82.0, f);

      mercBandEl.textContent = "Clairaut band |\u03C6| \u2264 " + res.phiMaxDeg.toFixed(1) + "\u00B0";

      const xOf = (lon) => pad.l + ((lon + 180.0) / 360.0) * pw;
      const yOf = (lat) => pad.t + (0.5 - isometricLat(lat, f) / (2.0 * psiLim)) * ph;

      // Clairaut turning latitude band shading
      if (res.phiMaxDeg < 82.0) {
        const yTop = yOf(res.phiMaxDeg);
        const yBot = yOf(-res.phiMaxDeg);
        ctx.fillStyle = "rgba(56, 189, 248, 0.055)";
        ctx.fillRect(pad.l, yTop, pw, yBot - yTop);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.42)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.l, yTop); ctx.lineTo(pad.l + pw, yTop);
        ctx.moveTo(pad.l, yBot); ctx.lineTo(pad.l + pw, yBot);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Grid lines & labels
      ctx.font = "10px monospace";
      ctx.fillStyle = "#64748b";
      for (const lat of [-75, -60, -30, 0, 30, 60, 75]) {
        const y = yOf(lat);
        ctx.strokeStyle = lat === 0 ? "rgba(100, 148, 210, 0.65)" : "rgba(44, 76, 122, 0.35)";
        ctx.lineWidth = lat === 0 ? 1.15 : 0.75;
        ctx.setLineDash(lat === 0 ? [5, 4] : []);
        ctx.beginPath();
        ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.textAlign = "right";
        ctx.fillText((lat > 0 ? "+" : "") + lat + "\u00B0", pad.l - 5, y + 3.5);
      }
      for (const lon of [-180, -120, -60, 0, 60, 120, 180]) {
        const x = xOf(lon);
        ctx.strokeStyle = lon === 0 ? "rgba(86, 128, 186, 0.48)" : "rgba(44, 76, 122, 0.32)";
        ctx.lineWidth = 0.75;
        ctx.beginPath();
        ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(lon + "\u00B0", x, pad.t + ph + 15);
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, pw, ph);
      ctx.clip();

      const drawMercLine = (pts, style, width, dash) => {
        if (!pts || pts.length < 2) return;
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        ctx.setLineDash(dash || []);
        ctx.lineCap = "round";
        ctx.beginPath();
        let open = false;
        let prevLon = 0;
        for (let i = 0; i < pts.length; i++) {
          const [lat, lon] = pts[i];
          if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 84.0) {
            open = false;
            continue;
          }
          const x = xOf(lon), y = yOf(lat);
          if (open && Math.abs(lon - prevLon) < 160.0) {
            ctx.lineTo(x, y);
          } else {
            ctx.moveTo(x, y);
            open = true;
          }
          prevLon = lon;
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };

      drawMercLine(res.geodExt, "rgba(56, 189, 248, 0.25)", 1.35, [5, 5]);
      drawMercLine(res.rhumbExt, "rgba(245, 158, 11, 0.25)", 1.35, [5, 5]);
      drawMercLine(res.geodMain, "rgba(56, 189, 248, 0.22)", 6.0);
      drawMercLine(res.geodMain, "#38bdf8", 2.4);
      drawMercLine(res.rhumbMain, "rgba(245, 158, 11, 0.22)", 6.0);
      drawMercLine(res.rhumbMain, "#f59e0b", 2.4);

      for (const ep of res.endpoints) {
        if (Math.abs(ep.lat) <= 84.0) {
          ctx.fillStyle = ep.col;
          ctx.strokeStyle = "#070e1c";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(xOf(ep.lon), yOf(ep.lat), 3.4, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      res.hits.forEach((hit, idx) => {
        const px = xOf(hit.lon), py = yOf(hit.lat);
        const sel = idx === state.selectedHit;
        ctx.fillStyle = sel ? "rgba(52, 211, 153, 0.36)" : "rgba(52, 211, 153, 0.20)";
        ctx.beginPath();
        ctx.arc(px, py, sel ? 14 : 9.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = sel ? 2.5 : 1.9;
        ctx.beginPath();
        ctx.arc(px, py, sel ? 5.0 : 4.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#f8fafc";
        ctx.font = "700 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText(String(idx + 1), px + 7, py - 6);
      });

      ctx.restore();

      // Plot frame
      ctx.strokeStyle = "#22395d";
      ctx.lineWidth = 1;
      ctx.strokeRect(pad.l, pad.t, pw, ph);
    }

    function renderTableAndStats(res) {
      stCountEl.textContent = String(res.hits.length);
      const maxGap = res.hits.length ? Math.max(...res.hits.map((h) => h.gap)) : NaN;
      stGapEl.textContent = res.hits.length ? fmtGap(maxGap) : "\u2014";
      stTimeEl.textContent =
        res.solveUs <= 0.05
          ? "< 1 \u00B5s"
          : res.solveUs < 1000
            ? res.solveUs.toFixed(1) + " \u00B5s"
            : (res.solveUs / 1000).toFixed(2) + " ms";
      stExtraLblEl.textContent = res.extraLbl;
      stExtraEl.textContent = res.extraVal;

      hitsBodyEl.innerHTML = "";
      if (!res.hits.length) {
        const tr = document.createElement("tr");
        tr.innerHTML = '<td colspan="6" class="dex-empty">No crossings found for the current parameters.</td>';
        hitsBodyEl.appendChild(tr);
        return;
      }
      res.hits.forEach((h, idx) => {
        const tr = document.createElement("tr");
        tr.className = "dex-hit-row" + (idx === state.selectedHit ? " selected" : "");
        tr.innerHTML =
          "<td><strong>" + (idx + 1) + "</strong></td>" +
          "<td>" + fmtDeg(h.lat) + "</td>" +
          "<td>" + fmtDeg(h.lon) + "</td>" +
          "<td>" + fmtDist(h.sg) + "</td>" +
          "<td>" + fmtDist(h.sr) + "</td>" +
          "<td>" + fmtGap(h.gap) + "</td>";
        tr.addEventListener("click", () => {
          state.selectedHit = idx;
          state.view.lat = Math.max(-85, Math.min(85, h.lat));
          state.view.lon = h.lon;
          drawAll();
        });
        hitsBodyEl.appendChild(tr);
      });
    }

    function drawAll() {
      if (!state.lastResult) return;
      drawGlobe(state.lastResult);
      drawMercator(state.lastResult);
      renderTableAndStats(state.lastResult);
    }

    function recomputeAndDraw() {
      if (!wasm) return;
      state.lastResult = recompute();
      drawAll();
    }

    function buildPythonSnippet() {
      const ell = ELLIPSOIDS[state.ellKey];
      const ellArg = state.ellKey === "wgs84" ? "" : ", ellipsoid=" + ell.py;
      if (state.mode === "segment") {
        const s = state.seg;
        return [
          "import dromic",
          "",
          "lats, lons, s_geod, s_rhumb = dromic.geodesic_rhumb_segment_intersections(",
          "    " + s.gla1 + ", " + s.glo1 + ", " + s.gla2 + ", " + s.glo2 + ",  # geodesic segment",
          "    " + s.rla1 + ", " + s.rlo1 + ", " + s.rla2 + ", " + s.rlo2 + ellArg + ",  # rhumb segment",
          ")",
          "for i in range(len(lats)):",
          "    print(f'#{i+1}: ({lats[i]:.6f}, {lons[i]:.6f})  s_g={s_geod[i]/1e3:.2f} km  s_r={s_rhumb[i]/1e3:.2f} km')",
        ].join("\n");
      }
      const u = state.unb;
      if (state.mode === "closest") {
        return [
          "import dromic",
          "",
          "lat, lon, s_geod, s_rhumb = dromic.geodesic_rhumb_intersect(",
          "    " + u.gla + ", " + u.glo + ", " + u.gazi + ",  # geodesic (lat, lon, azi)",
          "    " + u.rla + ", " + u.rlo + ", " + u.razi + ellArg + ",  # loxodrome (lat, lon, azi)",
          ")",
          "print(f'Closest crossing: ({lat:.6f}, {lon:.6f})  s_g={s_geod/1e3:.2f} km  s_r={s_rhumb/1e3:.2f} km')",
        ].join("\n");
      }
      const r = state.range;
      return [
        "import dromic",
        "",
        "lats, lons, s_geod, s_rhumb = dromic.geodesic_rhumb_intersections_within(",
        "    " + u.gla + ", " + u.glo + ", " + u.gazi + ",",
        "    " + u.rla + ", " + u.rlo + ", " + u.razi + ",",
        "    s_geod_min=" + (r.sMinKm * 1000) + ", s_geod_max=" + (r.sMaxKm * 1000) + ", max_hits=" + r.maxHits + ellArg + ",",
        ")",
        "for i in range(len(lats)):",
        "    print(f'#{i+1}: ({lats[i]:.6f}, {lons[i]:.6f})  s_g={s_geod[i]/1e3:.2f} km  s_r={s_rhumb[i]/1e3:.2f} km')",
      ].join("\n");
    }

    // Drag to rotate 3D globe
    let drag = null;
    globeCanvas.addEventListener("pointerdown", (ev) => {
      globeCanvas.setPointerCapture(ev.pointerId);
      drag = { x: ev.clientX, y: ev.clientY, lat: state.view.lat, lon: state.view.lon };
    });
    globeCanvas.addEventListener("pointermove", (ev) => {
      if (!drag) return;
      const dx = ev.clientX - drag.x;
      const dy = ev.clientY - drag.y;
      const sens = 0.36 / state.view.zoom;
      state.view.lon = ((drag.lon - dx * sens + 540) % 360) - 180;
      state.view.lat = Math.max(-88, Math.min(88, drag.lat + dy * sens));
      if (state.lastResult) drawGlobe(state.lastResult);
    });
    const endDrag = () => { drag = null; };
    globeCanvas.addEventListener("pointerup", endDrag);
    globeCanvas.addEventListener("pointercancel", endDrag);

    document.getElementById("dex-zoom-in").addEventListener("click", () => {
      state.view.zoom = Math.min(3.5, state.view.zoom * 1.25);
      if (state.lastResult) drawGlobe(state.lastResult);
    });
    document.getElementById("dex-zoom-out").addEventListener("click", () => {
      state.view.zoom = Math.max(0.75, state.view.zoom / 1.25);
      if (state.lastResult) drawGlobe(state.lastResult);
    });
    document.getElementById("dex-center").addEventListener("click", () => {
      if (state.lastResult && state.lastResult.hits.length) {
        const h = state.lastResult.hits[Math.floor(state.lastResult.hits.length / 2)];
        state.view.lat = Math.max(-85, Math.min(85, h.lat));
        state.view.lon = h.lon;
        state.view.zoom = 1.05;
      } else {
        const p = PRESETS[state.presetKey];
        state.view = { ...p.view };
      }
      if (state.lastResult) drawGlobe(state.lastResult);
    });
    copyBtn.addEventListener("click", async () => {
      const code = buildPythonSnippet();
      try {
        await navigator.clipboard.writeText(code);
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy Python"; }, 1400);
      } catch (_) {
        window.prompt("Copy Python snippet:", code);
      }
    });

    presetEl.addEventListener("change", () => applyPreset(presetEl.value));
    ellEl.addEventListener("change", () => {
      state.ellKey = ellEl.value;
      recomputeAndDraw();
    });
    for (const btn of tabBtns) {
      btn.addEventListener("click", () => {
        state.mode = btn.dataset.mode;
        state.selectedHit = -1;
        rebuildControls();
        recomputeAndDraw();
      });
    }
    window.addEventListener("resize", () => {
      if (state.lastResult) {
        drawGlobe(state.lastResult);
        drawMercator(state.lastResult);
      }
    });

    applyPreset("trans_eq");

    getWasm()
      .then((mod) => {
        wasm = mod;
        const kb = Math.round(mod.byteLength / 1024);
        badgeEl.className = "dex-badge dex-badge-ready";
        badgeEl.textContent = "WASM Ready \u00B7 dromic-core v1.1.0 (" + kb + " KB)";
        recomputeAndDraw();
      })
      .catch((err) => {
        badgeEl.className = "dex-badge dex-badge-err";
        badgeEl.textContent = "WASM Load Error";
        hitsBodyEl.innerHTML =
          '<tr><td colspan="6" class="dex-empty">Failed to load WebAssembly engine: ' +
          String(err) + "</td></tr>";
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initExplorer);
  } else {
    initExplorer();
  }
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(initExplorer);
  }
})();
</script>
