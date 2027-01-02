---
title: Interactive 3D Crossing Explorer
description: Live 60 FPS WebAssembly 3D orthographic ellipsoid globe and ellipsoidal Mercator explorer for exact geodesic & rhumb-line intersections, Karney's conjecture, Closest Point of Approach (CPA), and 3-D WGS84 horizon & line-of-sight powered by Rust dromic-core.
hide:
  - navigation
  - toc
---

# Interactive Crossing Explorer

Explore exact ellipsoidal **geodesics**, **rhumb lines**, **Closest Point of Approach (CPA)**, and **3-D horizon &amp; line-of-sight** live at 60 FPS via Rust `dromic-core` WASM &mdash; rotate the globe, drag Mercator pins, or press **Play**.

<div id="dromic-explorer" class="dex-root">
  <!-- 1. Preset pill bar + compact utility controls -->
  <div class="dex-topbar">
    <div class="dex-preset-bar" role="group" aria-label="Interactive Presets">
      <button type="button" class="dex-preset-pill active" data-preset="trans_eq" aria-pressed="true">3 Crossings</button>
      <button type="button" class="dex-preset-pill" data-preset="tangency" aria-pressed="false">Tangency</button>
      <button type="button" class="dex-preset-pill" data-preset="spiral" aria-pressed="false">847-Wrap Spiral</button>
      <button type="button" class="dex-preset-pill" data-preset="polar" aria-pressed="false">Near-Polar</button>
      <button type="button" class="dex-preset-pill" data-preset="maritime" aria-pressed="false">Trans-Atlantic</button>
      <button type="button" class="dex-preset-pill" data-preset="orbit" aria-pressed="false">Full Orbit</button>
      <button type="button" class="dex-preset-pill" data-preset="two_geod" aria-pressed="false">Two Geodesics</button>
      <button type="button" class="dex-preset-pill" data-preset="karney" aria-pressed="false">Karney Conjecture</button>
      <button type="button" class="dex-preset-pill" data-preset="cpa" aria-pressed="false">Closest Approach</button>
      <button type="button" class="dex-preset-pill" data-preset="los" aria-pressed="false">3D Horizon &amp; LOS</button>
    </div>
    <div class="dex-topbar-right">
      <span id="dex-wasm-badge" class="dex-badge dex-badge-loading" data-state="loading" title="dromic-core WebAssembly solver status"><span class="dex-status-dot"></span><span class="dex-badge-text">Loading WASM</span></span>
      <button type="button" id="dex-copy-py" class="dex-btn dex-btn-ghost" title="Copy equivalent Python snippet"><span id="dex-copy-ico" class="dex-ico-slot" aria-hidden="true"><svg class="dex-ico" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="5.5" y="2.2" width="8.3" height="9.6" rx="1.5"/><path d="M10.5 11.8v.7a1.5 1.5 0 0 1-1.5 1.5H3.7a1.5 1.5 0 0 1-1.5-1.5V5.7a1.5 1.5 0 0 1 1.5-1.5h1.8"/></svg></span><span id="dex-copy-label">Copy Python</span></button>
      <a href="https://github.com/that-github-user/dromic" target="_blank" rel="noopener noreferrer" class="dex-btn dex-btn-gh" title="View source &amp; star dromic on GitHub"><svg class="dex-ico" viewBox="0 0 16 16" width="13" height="13" fill="currentColor" aria-hidden="true"><path d="M8 .25a.75.75 0 0 1 .673.418l1.882 3.815 4.21.612a.75.75 0 0 1 .416 1.279l-3.046 2.97.719 4.192a.75.75 0 0 1-1.088.791L8 12.347l-3.766 1.98a.75.75 0 0 1-1.088-.79l.72-4.194L.818 6.374a.75.75 0 0 1 .416-1.28l4.21-.611L7.327.668A.75.75 0 0 1 8 .25Z"/></svg><span>GitHub</span></a>
    </div>
  </div>
  <!-- 2. Fixed-height 1-line narrative strip -->
  <div id="dex-note" class="dex-note" aria-live="polite"></div>
  <!-- 3. Hero twin-canvas stage -->
  <div class="dex-canvases">
    <div class="dex-panel">
      <div class="dex-panel-hdr">
        <span class="dex-panel-title"><strong>3D Orthographic Globe</strong><span class="dex-hdr-sep">&middot;</span><span class="dex-hdr-cue">Drag to rotate</span></span>
        <span id="dex-globe-angle" class="dex-mono-dim">6.0&deg;N, 0.0&deg;E</span>
      </div>
      <div class="dex-canvas-stage" id="dex-globe-stage">
        <canvas id="dex-globe" class="dex-canvas"></canvas>
        <div id="dex-shape-callout" class="dex-shape-badge" hidden></div>
        <div id="dex-spiral-callout" class="dex-spiral-badge" hidden></div>
        <div class="dex-globe-hud" role="group" aria-label="Globe camera controls">
          <button type="button" id="dex-zoom-in" class="dex-hud-btn" title="Zoom in" aria-label="Zoom in"><svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" aria-hidden="true"><path d="M8 3.2v9.6M3.2 8h9.6"/></svg></button>
          <button type="button" id="dex-zoom-out" class="dex-hud-btn" title="Zoom out" aria-label="Zoom out"><svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" aria-hidden="true"><path d="M3.2 8h9.6"/></svg></button>
          <button type="button" id="dex-center" class="dex-hud-btn dex-hud-btn-wide" title="Center globe on crossings"><svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="4"/><path d="M8 1.6v2.2M8 12.2v2.2M1.6 8h2.2M12.2 8h2.2"/></svg><span>Center</span></button>
        </div>
        <div id="dex-globe-tip" class="dex-tip" aria-hidden="true"></div>
      </div>
    </div>
    <div class="dex-panel">
      <div class="dex-panel-hdr">
        <span class="dex-panel-title"><strong>Ellipsoidal Mercator (&Lambda;, &psi;)</strong><span class="dex-hdr-sep">&middot;</span><span class="dex-hdr-cue">Drag pins to edit</span></span>
        <span id="dex-merc-band" class="dex-mono-dim">|&phi;| &le; 56.2&deg;</span>
      </div>
      <div class="dex-canvas-stage" id="dex-merc-stage">
        <canvas id="dex-mercator" class="dex-canvas"></canvas>
        <div id="dex-merc-tip" class="dex-tip" aria-hidden="true"></div>
      </div>
    </div>
  </div>
  <!-- Slim legend strip + active ellipsoid badge -->
  <div class="dex-legend">
    <div class="dex-legend-items">
      <span><i class="dex-swatch dex-sw-geod"></i><span id="dex-leg-1-lbl">Geodesic</span></span>
      <span><i class="dex-swatch dex-sw-rhumb"></i><span id="dex-leg-2-lbl">Loxodrome</span></span>
      <span><i class="dex-swatch dex-sw-hit"></i><span id="dex-leg-hit-lbl">Crossing</span></span>
      <span id="dex-leg-band"><i class="dex-swatch dex-sw-band"></i>Clairaut &plusmn;&phi;<sub>max</sub></span>
    </div>
    <div class="dex-legend-right">
      <button type="button" id="dex-land-toggle" class="dex-ell-pill is-on" aria-pressed="true" title="Toggle Natural Earth coastlines (WGS84 / Sphere)">Coastlines</button>
      <button type="button" id="dex-ell-badge" class="dex-ell-pill" title="Click to change ellipsoid in Fine-Tune">WGS84</button>
    </div>
  </div>
  <!-- 4. Contextual hero control deck -->
  <div class="dex-hero-deck">
    <button type="button" id="dex-play-btn" class="dex-play-btn" aria-pressed="false" title="Animate parameter sweep">
      <span class="dex-play-ico" id="dex-play-ico" aria-hidden="true"><svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor"><path d="M4.6 3.1a.7.7 0 0 1 1.05-.6l7.5 4.9a.7.7 0 0 1 0 1.2l-7.5 4.9a.7.7 0 0 1-1.05-.6V3.1Z"/></svg></span>
      <span id="dex-play-lbl">Play</span>
    </button>
    <div class="dex-hero-slider-wrap">
      <label id="dex-hero-label" class="dex-hero-label" for="dex-hero-slider">Rhumb Tilt</label>
      <input type="range" id="dex-hero-slider" class="dex-hero-range" min="18" max="76" step="0.5" value="50" />
      <span id="dex-hero-val" class="dex-hero-val">&plusmn;50.0&deg;</span>
    </div>
    <button type="button" id="dex-finetune-toggle" class="dex-ft-toggle" aria-expanded="false" aria-controls="dex-finetune-drawer">
      <svg class="dex-ico" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="5.5" cy="4.5" r="1.4" fill="currentColor" stroke="none"/><circle cx="10.5" cy="8" r="1.4" fill="currentColor" stroke="none"/><circle cx="6.5" cy="11.5" r="1.4" fill="currentColor" stroke="none"/></svg>
      <span>Fine-Tune</span>
      <svg class="dex-ft-chev" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>
      <span class="dex-ft-dot" id="dex-ft-dot" aria-hidden="true"></span>
    </button>
  </div>
  <!-- 5. Collapsible Fine-Tune & Ellipsoid drawer (collapsed by default) -->
  <div id="dex-finetune-drawer" class="dex-drawer" hidden>
    <div class="dex-drawer-top">
      <div id="dex-mode-group" class="dex-drawer-group">
        <span class="dex-drawer-lbl">Mode</span>
        <div class="dex-tabs" role="tablist" aria-label="Query Mode">
          <button type="button" class="dex-tab active" data-mode="segment" role="tab" aria-selected="true">Finite Segments</button>
          <button type="button" class="dex-tab" data-mode="closest" role="tab" aria-selected="false">Closest Unbounded</button>
          <button type="button" class="dex-tab" data-mode="within" role="tab" aria-selected="false">Within Range</button>
        </div>
      </div>
      <div id="dex-ell-group" class="dex-drawer-group">
        <span class="dex-drawer-lbl">Ellipsoid</span>
        <div class="dex-ell-chips" role="group" aria-label="Reference Ellipsoid">
          <button type="button" class="dex-ell-chip active" data-ell="wgs84" aria-pressed="true">WGS84</button>
          <button type="button" class="dex-ell-chip" data-ell="mars" aria-pressed="false">Mars</button>
          <button type="button" class="dex-ell-chip" data-ell="sphere" aria-pressed="false">Sphere</button>
          <button type="button" class="dex-ell-chip" data-ell="oblate" aria-pressed="false">Oblate +0.01</button>
          <button type="button" class="dex-ell-chip" data-ell="prolate" aria-pressed="false">Prolate &minus;0.01</button>
        </div>
        <button type="button" id="dex-reset-btn" class="dex-btn dex-btn-reset" title="Reset preset parameters">Reset</button>
      </div>
    </div>
    <div class="dex-controls">
      <div class="dex-ctrl-card dex-card-geod">
        <div class="dex-ctrl-title"><span class="dex-dot dex-dot-geod"></span><span id="dex-ctrl-title-1">Geodesic (Orthodrome)</span></div>
        <div id="dex-ctrl-geod" class="dex-sliders"></div>
      </div>
      <div class="dex-ctrl-card dex-card-rhumb">
        <div class="dex-ctrl-title"><span class="dex-dot dex-dot-rhumb"></span><span id="dex-ctrl-title-2">Loxodrome (Rhumb Line)</span></div>
        <div id="dex-ctrl-rhumb" class="dex-sliders"></div>
      </div>
    </div>
    <div id="dex-range-wrap" class="dex-ctrl-card dex-range-card" hidden>
      <div class="dex-ctrl-title"><span class="dex-dot dex-dot-hit"></span><span id="dex-ctrl-title-range">Geodesic Arc Window &amp; Enumeration Limit</span></div>
      <div id="dex-ctrl-range" class="dex-sliders dex-sliders-row"></div>
    </div>
  </div>
  <!-- 6. Fixed-height telemetry strip (4 KPI cards) -->
  <div class="dex-stats">
    <div class="dex-stat">
      <div id="dex-st-lbl-1" class="dex-stat-lbl">Crossings Found</div>
      <div id="dex-st-count" class="dex-stat-val">&mdash;</div>
    </div>
    <div class="dex-stat" title="Maximum orthogonal ellipsoidal distance from the reported crossing point to both curves">
      <div id="dex-st-lbl-2" class="dex-stat-lbl">Max Curve Gap</div>
      <div id="dex-st-gap" class="dex-stat-val">&mdash;</div>
    </div>
    <div class="dex-stat">
      <div class="dex-stat-lbl">WASM Solve Time</div>
      <div id="dex-st-time" class="dex-stat-val">&mdash;</div>
    </div>
    <div class="dex-stat">
      <div id="dex-st-extra-lbl" class="dex-stat-lbl">Geod / Rhumb</div>
      <div id="dex-st-extra" class="dex-stat-val">&mdash;</div>
    </div>
  </div>
  <!-- 7. Stable fixed-height crossing table -->
  <div class="dex-table-wrap">
    <table class="dex-table">
      <colgroup>
        <col style="width:7%;" />
        <col style="width:18%;" />
        <col style="width:18%;" />
        <col style="width:21%;" />
        <col style="width:21%;" />
        <col style="width:15%;" />
      </colgroup>
      <thead>
        <tr>
          <th>#</th>
          <th>Latitude (&deg;)</th>
          <th>Longitude (&deg;)</th>
          <th id="dex-th-s1">Geodesic Arc s<sub>g</sub></th>
          <th id="dex-th-s2">Rhumb Arc s<sub>r</sub></th>
          <th id="dex-th-gap" title="Orthogonal ellipsoidal distance from the reported crossing to both curves">Curve Gap</th>
        </tr>
      </thead>
      <tbody id="dex-hits-body">
        <tr><td colspan="6" class="dex-empty">Loading WebAssembly solver&hellip;</td></tr>
      </tbody>
    </table>
  </div>
</div>

<style>
/* Full-width responsive viewport strictly scoped to the Explorer page (zero impact on prose pages) */
body:has(#dromic-explorer) .md-grid {
  max-width: min(1720px, 97vw);
}
/* Hide static desktop sidebars while preserving Material's mobile navigation drawer (< 76.25em) */
@media screen and (min-width: 76.25em) {
  body:has(#dromic-explorer) .md-sidebar--primary {
    display: none;
  }
}
body:has(#dromic-explorer) .md-sidebar--secondary {
  display: none;
}
body:has(#dromic-explorer) .md-content {
  max-width: none;
}
body:has(#dromic-explorer) .md-content__inner {
  margin: 0 0.75rem 1.2rem;
  padding-top: 0.45rem;
}
body:has(#dromic-explorer) .md-content__inner > h1 {
  margin: 0 0 0.25rem;
  font-size: 1.5rem;
}
body:has(#dromic-explorer) .md-content__inner > p:first-of-type {
  margin: 0 0 0.45rem;
  font-size: 0.84rem;
}
.dex-root {
  --dex-bg-card: #ffffff;
  --dex-bg-subtle: #f8fafc;
  --dex-bg-pill: #f1f5f9;
  --dex-bg-pill-hover: #e2e8f0;
  --dex-border: rgba(15, 23, 42, 0.13);
  --dex-border-strong: rgba(15, 23, 42, 0.22);
  --dex-fg: #0f172a;
  --dex-fg-muted: #475569;
  --dex-fg-dim: #64748b;
  --dex-accent: #0284c7;
  --dex-accent-soft: rgba(2, 132, 199, 0.11);
  --dex-accent-border: rgba(2, 132, 199, 0.38);
  --dex-geod: #0284c7;
  --dex-rhumb: #d97706;
  --dex-ok: #059669;
  --dex-ok-bg: rgba(5, 150, 105, 0.10);
  --dex-ok-border: rgba(5, 150, 105, 0.32);
  --dex-warn: #d97706;
  --dex-warn-bg: rgba(217, 119, 6, 0.10);
  --dex-warn-border: rgba(217, 119, 6, 0.34);
  --dex-err: #dc2626;
  --dex-err-bg: rgba(220, 38, 38, 0.10);
  --dex-err-border: rgba(220, 38, 38, 0.34);
  --dex-shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  --dex-shadow-panel: 0 8px 24px rgba(15, 23, 42, 0.14), 0 2px 6px rgba(15, 23, 42, 0.08);
  --dex-panel-border: rgba(15, 23, 42, 0.24);
  --dex-table-head: #f1f5f9;
  --dex-row-hover: rgba(2, 132, 199, 0.08);
  --dex-row-sel: rgba(5, 150, 105, 0.13);
  --dex-input-bg: #ffffff;
  --dex-track-bg: #cbd5e1;
  --dex-mono: var(--md-code-font-family, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace);
  margin-top: 0.45rem;
  font-size: 0.84rem;
  color: var(--dex-fg);
}
[data-md-color-scheme="slate"] .dex-root {
  --dex-bg-card: rgba(15, 23, 42, 0.74);
  --dex-bg-subtle: rgba(15, 23, 42, 0.52);
  --dex-bg-pill: rgba(30, 41, 59, 0.76);
  --dex-bg-pill-hover: rgba(51, 65, 85, 0.86);
  --dex-border: rgba(148, 163, 184, 0.18);
  --dex-border-strong: rgba(148, 163, 184, 0.30);
  --dex-fg: #f1f5f9;
  --dex-fg-muted: #cbd5e1;
  --dex-fg-dim: #94a3b8;
  --dex-accent: #38bdf8;
  --dex-accent-soft: rgba(56, 189, 248, 0.16);
  --dex-accent-border: rgba(56, 189, 248, 0.44);
  --dex-geod: #38bdf8;
  --dex-rhumb: #fbbf24;
  --dex-ok: #34d399;
  --dex-ok-bg: rgba(16, 185, 129, 0.14);
  --dex-ok-border: rgba(16, 185, 129, 0.36);
  --dex-warn: #fbbf24;
  --dex-warn-bg: rgba(245, 158, 11, 0.14);
  --dex-warn-border: rgba(245, 158, 11, 0.36);
  --dex-err: #f87171;
  --dex-err-bg: rgba(239, 68, 68, 0.14);
  --dex-err-border: rgba(239, 68, 68, 0.36);
  --dex-shadow-sm: 0 2px 8px rgba(0, 0, 0, 0.24);
  --dex-shadow-panel: 0 10px 28px rgba(0, 0, 0, 0.40);
  --dex-panel-border: #1e3557;
  --dex-table-head: #0d182d;
  --dex-row-hover: rgba(56, 189, 248, 0.12);
  --dex-row-sel: rgba(16, 185, 129, 0.18);
  --dex-input-bg: #070e1c;
  --dex-track-bg: #263a57;
}
.dex-root *, .dex-root *::before, .dex-root *::after {
  box-sizing: border-box;
}
/* 1. Topbar: preset pills + utility cluster */
.dex-topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.42rem;
  margin-bottom: 0.42rem;
}
.dex-preset-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem;
}
.dex-preset-pill {
  appearance: none;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-pill);
  color: var(--dex-fg-muted);
  border-radius: 999px;
  padding: 0.32rem 0.72rem;
  font-size: 0.75rem;
  font-weight: 600;
  line-height: 1.25;
  white-space: nowrap;
  cursor: pointer;
  transition: background-color 0.15s, border-color 0.15s, color 0.15s, box-shadow 0.15s;
}
.dex-preset-pill:hover {
  background: var(--dex-bg-pill-hover);
  border-color: var(--dex-border-strong);
  color: var(--dex-fg);
}
.dex-preset-pill.active {
  background: var(--dex-accent);
  border-color: var(--dex-accent);
  color: #ffffff;
  box-shadow: 0 0 0 3px var(--dex-accent-soft);
}
[data-md-color-scheme="slate"] .dex-preset-pill.active {
  color: #041222;
}
.dex-topbar-right {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
  flex-shrink: 0;
  max-width: 100%;
}
.dex-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.38rem;
  min-width: 108px;
  height: 28px;
  padding: 0 0.62rem;
  border-radius: 999px;
  font-family: var(--dex-mono);
  font-size: 0.7rem;
  font-weight: 600;
  white-space: nowrap;
  border: 1px solid transparent;
}
.dex-status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}
.dex-badge-loading {
  background: var(--dex-warn-bg);
  color: var(--dex-warn);
  border-color: var(--dex-warn-border);
}
.dex-badge-loading .dex-status-dot {
  background: var(--dex-warn);
  animation: dex-pulse 1.2s ease-in-out infinite;
}
.dex-badge-ready {
  background: var(--dex-ok-bg);
  color: var(--dex-ok);
  border-color: var(--dex-ok-border);
}
.dex-badge-ready .dex-status-dot {
  background: var(--dex-ok);
  box-shadow: 0 0 6px var(--dex-ok);
}
.dex-badge-err {
  background: var(--dex-err-bg);
  color: var(--dex-err);
  border-color: var(--dex-err-border);
}
.dex-badge-err .dex-status-dot {
  background: var(--dex-err);
}
@keyframes dex-pulse {
  0%, 100% { opacity: 0.35; }
  50% { opacity: 1; }
}
.dex-btn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.34rem;
  height: 28px;
  padding: 0 0.65rem;
  border-radius: 7px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
  color: var(--dex-fg-muted);
  font-size: 0.74rem;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: border-color 0.15s, color 0.15s, background-color 0.15s;
}
.dex-btn:hover {
  border-color: var(--dex-accent-border);
  color: var(--dex-accent);
  background: var(--dex-accent-soft);
}
.dex-btn-ghost {
  min-width: 108px;
}
.dex-root a.dex-btn-gh {
  text-decoration: none;
  color: var(--dex-fg-muted);
}
.dex-root a.dex-btn-gh:hover {
  color: var(--dex-accent);
}
.dex-root a.dex-btn-gh svg {
  color: #f59e0b;
}
.dex-ico {
  flex-shrink: 0;
  display: block;
}
.dex-ico-slot {
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
/* 2. Fixed-height 1-line narrative strip */
.dex-note {
  height: 32px;
  margin-bottom: 0.45rem;
  padding: 0 0.76rem;
  border-radius: 7px;
  border: 1px solid var(--dex-border);
  border-left: 3px solid var(--dex-accent);
  background: var(--dex-bg-subtle);
  color: var(--dex-fg-muted);
  font-size: 0.77rem;
  line-height: 1.25;
  display: flex;
  align-items: center;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
@media (max-width: 760px) {
  .dex-note {
    height: 48px;
    white-space: normal;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    padding: 0.35rem 0.7rem;
  }
}
/* 3. Hero twin canvases */
.dex-canvases {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.7rem;
}
@media (max-width: 680px) {
  .dex-canvases {
    grid-template-columns: 1fr;
  }
}
.dex-panel {
  border-radius: 11px;
  overflow: hidden;
  border: 1px solid var(--dex-panel-border);
  background: #070e1c;
  box-shadow: var(--dex-shadow-panel);
}
.dex-panel-hdr {
  height: 32px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  padding: 0 0.75rem;
  background: linear-gradient(180deg, #0d1a31 0%, #091326 100%);
  border-bottom: 1px solid rgba(56, 189, 248, 0.14);
  color: #f1f5f9;
  font-size: 0.75rem;
  white-space: nowrap;
  overflow: hidden;
}
.dex-panel-title {
  display: inline-flex;
  align-items: center;
  gap: 0.36rem;
  min-width: 0;
  overflow: hidden;
}
.dex-panel-title strong {
  font-weight: 700;
  color: #f8fafc;
}
.dex-hdr-sep {
  color: #4f6789;
  font-weight: 700;
}
.dex-hdr-cue {
  color: #849bb9;
  font-size: 0.69rem;
  font-weight: 500;
}
.dex-mono-dim {
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.7rem;
  color: #94a3b8;
  white-space: nowrap;
  flex-shrink: 0;
}
.dex-canvas-stage {
  position: relative;
  width: 100%;
  height: clamp(310px, 47vh, 540px);
  overflow: hidden;
  background: #070e1c;
}
@media (max-width: 680px) {
  .dex-canvas-stage {
    height: auto;
    aspect-ratio: 520 / 386;
  }
}
.dex-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  touch-action: none;
}
#dex-globe {
  cursor: grab;
}
#dex-globe.is-dragging {
  cursor: grabbing;
}
#dex-mercator {
  cursor: crosshair;
}
/* Floating glass micro-controls on Globe */
.dex-globe-hud {
  position: absolute;
  right: 10px;
  bottom: 10px;
  display: flex;
  align-items: center;
  gap: 4px;
  z-index: 4;
}
.dex-hud-btn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 26px;
  min-width: 26px;
  padding: 0 0.42rem;
  border-radius: 7px;
  border: 1px solid rgba(148, 163, 184, 0.28);
  background: rgba(9, 19, 38, 0.74);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  color: #e2e8f0;
  font-size: 0.75rem;
  font-weight: 600;
  line-height: 1;
  cursor: pointer;
  transition: border-color 0.14s, background-color 0.14s, color 0.14s;
}
.dex-hud-btn:hover {
  border-color: rgba(56, 189, 248, 0.65);
  background: rgba(14, 34, 66, 0.88);
  color: #38bdf8;
}
.dex-hud-btn-wide {
  gap: 0.3rem;
  padding: 0 0.58rem;
  font-size: 0.7rem;
}
.dex-shape-badge {
  position: absolute;
  left: 10px;
  top: 10px;
  z-index: 4;
  padding: 0.2rem 0.5rem;
  border-radius: 6px;
  border: 1px solid rgba(148, 163, 184, 0.30);
  background: rgba(9, 19, 38, 0.78);
  backdrop-filter: blur(6px);
  -webkit-backdrop-filter: blur(6px);
  color: #cbd5e1;
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.65rem;
  font-weight: 600;
  pointer-events: none;
  white-space: nowrap;
}
.dex-spiral-badge {
  position: absolute;
  left: 10px;
  bottom: 10px;
  z-index: 4;
  padding: 0.24rem 0.56rem;
  border-radius: 6px;
  border: 1px solid rgba(245, 158, 11, 0.48);
  background: rgba(12, 22, 42, 0.84);
  backdrop-filter: blur(6px);
  -webkit-backdrop-filter: blur(6px);
  color: #fbbf24;
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.67rem;
  font-weight: 600;
  pointer-events: none;
  white-space: nowrap;
}
/* Floating Glass HUD Tooltip */
.dex-tip {
  position: absolute;
  left: 0;
  top: 0;
  z-index: 6;
  pointer-events: none;
  opacity: 0;
  transform: translate3d(0, 0, 0);
  transition: opacity 0.08s ease-out;
  padding: 0.36rem 0.56rem;
  border-radius: 8px;
  border: 1px solid rgba(148, 163, 184, 0.30);
  background: rgba(8, 17, 34, 0.88);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  box-shadow: 0 8px 20px rgba(0, 0, 0, 0.42);
  color: #f1f5f9;
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.68rem;
  line-height: 1.42;
  white-space: nowrap;
  max-width: 240px;
}
.dex-tip.visible {
  opacity: 1;
}
.dex-tip-head {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  font-weight: 700;
  color: #f8fafc;
}
.dex-tip-sub {
  color: #94a3b8;
  font-size: 0.65rem;
}
.dex-tip-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}
/* Slim legend strip */
.dex-legend {
  height: 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin: 0.34rem 0 0.42rem;
  padding: 0 0.15rem;
  font-size: 0.73rem;
  color: var(--dex-fg-muted);
  white-space: nowrap;
  overflow: hidden;
}
.dex-legend-items {
  display: flex;
  align-items: center;
  gap: 0.95rem;
  overflow: hidden;
}
.dex-swatch {
  display: inline-block;
  width: 14px;
  height: 3.5px;
  vertical-align: middle;
  margin-right: 0.35rem;
  border-radius: 2px;
}
.dex-sw-geod { background: #38bdf8; box-shadow: 0 0 6px rgba(56, 189, 248, 0.55); }
.dex-sw-rhumb { background: #f59e0b; box-shadow: 0 0 6px rgba(245, 158, 11, 0.55); }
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
.dex-legend-right {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  flex-shrink: 0;
}
.dex-ell-pill {
  appearance: none;
  height: 22px;
  padding: 0 0.56rem;
  border-radius: 999px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-pill);
  color: var(--dex-fg-muted);
  font-family: var(--dex-mono);
  font-size: 0.68rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  flex-shrink: 0;
  transition: border-color 0.15s, background-color 0.15s, color 0.15s, opacity 0.15s;
}
.dex-ell-pill:hover:not(:disabled) {
  border-color: var(--dex-accent-border);
  color: var(--dex-accent);
}
.dex-ell-pill.is-custom,
.dex-ell-pill.is-on {
  background: var(--dex-accent-soft);
  border-color: var(--dex-accent-border);
  color: var(--dex-accent);
}
.dex-ell-pill:disabled {
  opacity: 0.42;
  cursor: default;
}
@media (max-width: 640px) {
  .dex-legend {
    height: auto;
    min-height: 24px;
    flex-wrap: wrap;
    row-gap: 0.28rem;
  }
  .dex-legend-items {
    flex-wrap: wrap;
    gap: 0.3rem 0.72rem;
  }
}
/* 4. Contextual hero control deck */
.dex-hero-deck {
  height: 46px;
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0 0.78rem;
  margin-bottom: 0.45rem;
  border-radius: 10px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
  box-shadow: var(--dex-shadow-sm);
  box-sizing: border-box;
  max-width: 100%;
}
.dex-play-btn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.36rem;
  width: 82px;
  height: 30px;
  flex-shrink: 0;
  border-radius: 8px;
  border: 1px solid var(--dex-accent);
  background: var(--dex-accent);
  color: #ffffff;
  font-size: 0.76rem;
  font-weight: 700;
  box-shadow: 0 1px 4px var(--dex-accent-soft);
  cursor: pointer;
  transition: filter 0.14s, background-color 0.15s, border-color 0.15s, box-shadow 0.15s;
}
[data-md-color-scheme="slate"] .dex-play-btn {
  color: #041222;
}
.dex-play-btn:hover {
  filter: brightness(1.08);
  box-shadow: 0 0 0 3px var(--dex-accent-soft);
}
.dex-play-btn.is-playing {
  background: var(--dex-ok);
  border-color: var(--dex-ok);
  color: #ffffff;
  box-shadow: 0 0 0 3px var(--dex-ok-bg);
}
[data-md-color-scheme="slate"] .dex-play-btn.is-playing {
  color: #041222;
}
.dex-play-ico {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  line-height: 1;
}
.dex-hero-slider-wrap {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 0.62rem;
}
.dex-hero-label {
  width: 92px;
  text-align: right;
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--dex-fg);
  white-space: nowrap;
  flex-shrink: 0;
}
.dex-hero-range {
  -webkit-appearance: none;
  appearance: none;
  flex: 1 1 0;
  min-width: 0;
  width: 100%;
  height: 6px;
  border-radius: 999px;
  background: linear-gradient(to right, var(--dex-accent) 0%, var(--dex-accent) var(--dex-pct, 50%), var(--dex-track-bg) var(--dex-pct, 50%), var(--dex-track-bg) 100%);
  outline: none;
  margin: 0;
  cursor: pointer;
}
.dex-hero-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--dex-accent);
  border: 2px solid #ffffff;
  box-shadow: 0 1px 6px rgba(2, 132, 199, 0.48);
  cursor: pointer;
  transition: transform 0.12s, box-shadow 0.12s;
}
.dex-hero-range::-webkit-slider-thumb:hover,
.dex-hero-range:active::-webkit-slider-thumb {
  transform: scale(1.14);
  box-shadow: 0 0 0 4px var(--dex-accent-soft), 0 1px 8px rgba(2, 132, 199, 0.55);
}
.dex-hero-range::-moz-range-thumb {
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--dex-accent);
  border: 2px solid #ffffff;
  box-shadow: 0 1px 6px rgba(2, 132, 199, 0.48);
  cursor: pointer;
  transition: transform 0.12s, box-shadow 0.12s;
}
.dex-hero-range::-moz-range-thumb:hover {
  transform: scale(1.14);
  box-shadow: 0 0 0 4px var(--dex-accent-soft), 0 1px 8px rgba(2, 132, 199, 0.55);
}
.dex-hero-val {
  min-width: 92px;
  padding: 0.18rem 0.5rem;
  border-radius: 6px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-subtle);
  color: var(--dex-fg);
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
  font-weight: 700;
  text-align: right;
  white-space: nowrap;
  flex-shrink: 0;
}
.dex-ft-toggle {
  position: relative;
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.36rem;
  height: 30px;
  padding: 0 0.72rem;
  flex-shrink: 0;
  border-radius: 8px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-pill);
  color: var(--dex-fg-muted);
  font-size: 0.75rem;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: border-color 0.15s, color 0.15s, background-color 0.15s;
}
.dex-ft-toggle:hover,
.dex-ft-toggle[aria-expanded="true"] {
  border-color: var(--dex-accent-border);
  background: var(--dex-accent-soft);
  color: var(--dex-accent);
}
.dex-ft-chev {
  display: block;
  flex-shrink: 0;
  transition: transform 0.18s ease;
}
.dex-ft-toggle[aria-expanded="true"] .dex-ft-chev {
  transform: rotate(180deg);
}
.dex-ft-dot {
  position: absolute;
  top: 4px;
  right: 4px;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: transparent;
  transition: background-color 0.15s;
  pointer-events: none;
}
.dex-ft-dot.active {
  background: var(--dex-rhumb);
  box-shadow: 0 0 6px var(--dex-rhumb);
}
/* 5. Collapsible Fine-Tune drawer */
.dex-drawer {
  margin-bottom: 0.55rem;
  padding: 0.75rem 0.85rem;
  border-radius: 10px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-subtle);
  box-shadow: var(--dex-shadow-sm);
}
.dex-drawer-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  margin-bottom: 0.68rem;
  padding-bottom: 0.62rem;
  border-bottom: 1px solid var(--dex-border);
}
.dex-drawer-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.42rem;
}
.dex-drawer-lbl {
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--dex-fg-dim);
}
.dex-tabs {
  display: inline-flex;
  flex-wrap: wrap;
  border-radius: 7px;
  overflow: hidden;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
}
.dex-tab {
  appearance: none;
  border: 0;
  padding: 0.3rem 0.62rem;
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
  background: transparent;
  color: var(--dex-fg-muted);
  white-space: nowrap;
  transition: background-color 0.14s, color 0.14s;
}
.dex-tab + .dex-tab {
  border-left: 1px solid var(--dex-border);
}
.dex-tab:hover {
  color: var(--dex-fg);
}
.dex-tab.active {
  background: var(--dex-accent);
  color: #ffffff;
}
[data-md-color-scheme="slate"] .dex-tab.active {
  color: #041222;
}
.dex-ell-chips {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 0.3rem;
}
.dex-ell-chip {
  appearance: none;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
  color: var(--dex-fg-muted);
  border-radius: 999px;
  padding: 0.24rem 0.58rem;
  font-size: 0.71rem;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: border-color 0.14s, background-color 0.14s, color 0.14s;
}
.dex-ell-chip:hover {
  border-color: var(--dex-border-strong);
  color: var(--dex-fg);
}
.dex-ell-chip.active {
  background: var(--dex-accent-soft);
  border-color: var(--dex-accent-border);
  color: var(--dex-accent);
}
.dex-btn-reset {
  height: 25px;
  padding: 0 0.55rem;
  font-size: 0.71rem;
}
.dex-controls {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.65rem;
}
@media (max-width: 760px) {
  .dex-controls {
    grid-template-columns: 1fr;
  }
}
.dex-ctrl-card {
  padding: 0.6rem 0.75rem;
  border-radius: 8px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
}
.dex-card-geod { border-top: 3px solid #38bdf8; }
.dex-card-rhumb { border-top: 3px solid #f59e0b; }
.dex-range-card { margin-top: 0.65rem; border-top: 3px solid #10b981; }
.dex-ctrl-title {
  display: flex;
  align-items: center;
  gap: 0.42rem;
  font-weight: 700;
  font-size: 0.76rem;
  color: var(--dex-fg);
  margin-bottom: 0.45rem;
}
.dex-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.dex-dot-geod { background: #38bdf8; }
.dex-dot-rhumb { background: #f59e0b; }
.dex-dot-hit { background: #10b981; }
.dex-sliders {
  display: grid;
  gap: 0.34rem;
}
.dex-sliders-row {
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.65rem;
}
@media (max-width: 720px) {
  .dex-sliders-row {
    grid-template-columns: 1fr;
  }
}
.dex-row {
  display: grid;
  grid-template-columns: 78px minmax(0, 1fr) 74px;
  align-items: center;
  gap: 0.42rem;
}
.dex-row label {
  font-size: 0.72rem;
  font-family: var(--dex-mono);
  color: var(--dex-fg-muted);
  white-space: nowrap;
}
.dex-row input[type="range"] {
  width: 100%;
  margin: 0;
  accent-color: #0284c7;
}
[data-md-color-scheme="slate"] .dex-row input[type="range"] {
  accent-color: #38bdf8;
}
.dex-card-rhumb .dex-row input[type="range"] {
  accent-color: #f59e0b;
}
.dex-range-card .dex-row input[type="range"] {
  accent-color: #10b981;
}
.dex-row input[type="number"] {
  width: 100%;
  height: 24px;
  padding: 0 0.32rem;
  border-radius: 5px;
  border: 1px solid var(--dex-border);
  background: var(--dex-input-bg);
  color: var(--dex-fg);
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  text-align: right;
}
/* 6. Fixed-height telemetry strip */
.dex-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.55rem;
  margin-bottom: 0.45rem;
}
@media (max-width: 720px) {
  .dex-stats {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.dex-stat {
  height: 54px;
  padding: 0 0.72rem;
  border-radius: 9px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
  box-shadow: var(--dex-shadow-sm);
  display: flex;
  flex-direction: column;
  justify-content: center;
  overflow: hidden;
}
.dex-stat-lbl {
  font-size: 0.66rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--dex-fg-dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  margin-bottom: 0.12rem;
}
.dex-lbl-math {
  text-transform: none;
  font-family: var(--dex-mono);
  letter-spacing: 0;
  font-weight: 600;
}
.dex-stat-val {
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.94rem;
  font-weight: 700;
  line-height: 1.22;
  color: var(--dex-fg);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dex-unit {
  font-size: 0.78em;
  font-weight: 500;
  opacity: 0.74;
}
.dex-c-geod { color: var(--dex-geod); }
.dex-c-rhumb { color: var(--dex-rhumb); }
.dex-c-ok { color: var(--dex-ok); }
/* 7. Stable fixed-height crossing table */
.dex-table-wrap {
  height: 170px;
  overflow-y: auto;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  scrollbar-gutter: stable;
  border-radius: 10px;
  border: 1px solid var(--dex-border);
  background: var(--dex-bg-card);
  box-shadow: var(--dex-shadow-sm);
}
.dex-root table.dex-table {
  width: 100%;
  min-width: 640px;
  margin: 0 !important;
  border: 0 !important;
  display: table !important;
  table-layout: fixed;
  border-collapse: separate;
  border-spacing: 0;
  font-family: var(--dex-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.74rem;
  background: transparent;
}
.dex-root table.dex-table th,
.dex-root table.dex-table td {
  height: 32px;
  padding: 0 0.58rem !important;
  text-align: right;
  vertical-align: middle;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  border: 0;
  border-bottom: 1px solid var(--dex-border);
  color: var(--dex-fg);
}
.dex-root table.dex-table th:first-child,
.dex-root table.dex-table td:first-child {
  text-align: center;
}
.dex-root table.dex-table thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  height: 32px;
  font-family: var(--md-text-font-family, system-ui, -apple-system, sans-serif);
  font-weight: 700;
  font-size: 0.71rem;
  color: var(--dex-fg-muted);
  background: var(--dex-table-head);
  border-bottom: 1px solid var(--dex-border-strong);
}
.dex-root table.dex-table tbody tr.dex-hit-row {
  cursor: pointer;
  transition: background-color 0.1s;
}
.dex-root table.dex-table tbody tr.dex-hit-row:hover,
.dex-root table.dex-table tbody tr.dex-hit-row.hovered {
  background: var(--dex-row-hover);
}
.dex-root table.dex-table tbody tr.dex-hit-row.selected {
  background: var(--dex-row-sel);
}
.dex-root table.dex-table td.dex-empty {
  text-align: center !important;
  color: var(--dex-fg-dim);
  height: 136px;
  border-bottom: 0;
}
.dex-c-err { color: var(--dex-err); }
.dex-ell-chip:disabled,
.dex-tab:disabled { opacity: 0.36; cursor: not-allowed; }
.dex-tab:disabled:hover,
.dex-ell-chip:disabled:hover { color: var(--dex-fg-muted); border-color: var(--dex-border); }
/* Mobile responsive overrides (placed last so cascade always overrides desktop rules) */
@media (max-width: 720px) {
  .dex-hero-deck {
    height: auto;
    flex-wrap: wrap;
    justify-content: space-between;
    row-gap: 0.48rem;
    padding: 0.5rem 0.68rem;
  }
  .dex-hero-slider-wrap {
    order: 3;
    flex: 1 0 100%;
    width: 100%;
    min-width: 0;
    gap: 0.48rem;
  }
  .dex-hero-label {
    width: auto;
    text-align: left;
    font-size: 0.72rem;
  }
  .dex-hero-val {
    min-width: 68px;
    padding: 0.16rem 0.42rem;
    font-size: 0.72rem;
  }
  .dex-stat {
    padding: 0 0.52rem;
  }
  .dex-stat-val {
    font-size: 0.78rem;
  }
}
@media (max-width: 680px) {
  .dex-hdr-sep,
  .dex-hdr-cue {
    display: none;
  }
  .dex-root table.dex-table {
    min-width: 700px;
    font-size: 0.71rem;
  }
  .dex-root table.dex-table th,
  .dex-root table.dex-table td {
    padding: 0 0.42rem !important;
  }
  .dex-root table.dex-table th:first-child,
  .dex-root table.dex-table td:first-child {
    position: sticky;
    left: 0;
    z-index: 1;
    background: var(--dex-bg-card);
    box-shadow: 1px 0 0 var(--dex-border);
  }
  .dex-root table.dex-table thead th:first-child {
    z-index: 3;
    background: var(--dex-table-head);
  }
}
</style>

<script>
(function () {
  const ELLIPSOIDS = {
    wgs84:   { name: "WGS84",        short: "WGS84",         a: 6378137.0,        f: 1.0 / 298.257223563,     py: "dromic.WGS84" },
    mars:    { name: "Mars",         short: "Mars",          a: 3396190.0,        f: 1.0 / 169.8944472236118, py: "dromic.MARS" },
    sphere:  { name: "Sphere",       short: "Sphere",        a: 6371008.77141506, f: 0.0,                     py: "dromic.Ellipsoid(6371008.77141506, 0.0)" },
    oblate:  { name: "Oblate +0.01", short: "Oblate +0.01",  a: 6378137.0,        f: 0.01,                    py: "dromic.Ellipsoid(6378137.0, 0.01)" },
    prolate: { name: "Prolate \u22120.01", short: "Prolate \u22120.01", a: 6378137.0, f: -0.01,               py: "dromic.Ellipsoid(6378137.0, -0.01)" },
  };

  const PRESETS = {
    trans_eq: {
      mode: "segment",
      ellipsoid: "wgs84",
      note: "Trans-equatorial S-curve: a straight Mercator rhumb line cuts the geodesic wave 3 times across the equator.",
      seg: { gla1: -45, glo1: -70, gla2: 45, glo2: 70, rla1: -50, rlo1: -70, rla2: 50, rlo2: 70 },
      unb: { gla: -45, glo: -70, gazi: 75.7217, rla: -50, rlo: -70, razi: 50.5438 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 6, lon: 0, zoom: 1.0 },
      hero: {
        label: "Rhumb Tilt",
        min: 18, max: 76, step: 0.5, periodSec: 7.5,
        get: (st) => Math.max(18, Math.min(76, Math.abs(st.seg.rla2))),
        set: (st, v) => { st.seg.rla1 = -v; st.seg.rla2 = v; },
        fmt: (v) => "\u00B1" + cleanZero(v, 0.05).toFixed(1) + "\u00B0",
      },
    },
    tangency: {
      mode: "within",
      ellipsoid: "wgs84",
      note: "Multiplicity-2 tangency: sweep Rhumb Lat past 45.0\u00B0 (Clairaut peak) as two crossings coalesce and vanish.",
      seg: { gla1: 0, glo1: 0, gla2: 45, glo2: 90, rla1: 44.5, rlo1: 20, rla2: 44.5, rlo2: 160 },
      unb: { gla: 0, glo: 0, gazi: 45, rla: 44.5, rlo: 0, razi: 90 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 40, lon: 90, zoom: 1.15 },
      hero: {
        label: "Rhumb Lat",
        min: 38.0, max: 47.0, step: 0.05, periodSec: 7.0,
        get: (st) => Math.max(38.0, Math.min(47.0, st.unb.rla)),
        set: (st, v) => { st.unb.rla = Number(v.toFixed(2)); },
        fmt: (v) => fmtLatHemi(v, 2),
      },
    },
    spiral: {
      mode: "closest",
      ellipsoid: "wgs84",
      note: "Theorem 6 tight spiral: ~847 wraps (31.36 M km) solved in O(1) time without stepping through loops.",
      seg: { gla1: 0, glo1: 0, gla2: 20, glo2: 90, rla1: 25, rlo1: 0, rla2: 19, rlo2: 90 },
      unb: { gla: 0, glo: 0, gazi: 70, rla: 25, rlo: 0, razi: 90.001 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 20, lon: 88, zoom: 1.05 },
      hero: {
        label: "Spiral Pitch",
        min: 0, max: 1, step: 0.002, periodSec: 8.5,
        get: (st) => {
          const delta = Math.max(0.001, st.unb.razi - 90.0);
          return Math.max(0, Math.min(1, Math.log(delta / 0.001) / Math.log(5000)));
        },
        set: (st, t) => {
          const azi = 90.0 + 0.001 * Math.pow(5000, Math.max(0, Math.min(1, t)));
          st.unb.razi = Number(azi.toFixed(4));
        },
        fmt: (t) => {
          const azi = 90.0 + 0.001 * Math.pow(5000, Math.max(0, Math.min(1, t)));
          return azi.toFixed(3) + "\u00B0";
        },
      },
    },
    polar: {
      mode: "segment",
      ellipsoid: "wgs84",
      note: "Near-polar geometry: geodesic grazes within 0.1\u00B0 of the North Pole while cutting an 88.8\u00B0N rhumb parallel.",
      seg: { gla1: 30, glo1: 0, gla2: 30, glo2: 179.8, rla1: 88.8, rlo1: -90, rla2: 88.8, rlo2: 90 },
      unb: { gla: 30, glo: 0, gazi: 0.1993, rla: 88.8, rlo: -90, razi: 90 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 76, lon: 85, zoom: 1.25 },
      hero: {
        label: "Arctic Lat",
        min: 65.0, max: 89.2, step: 0.1, periodSec: 7.5,
        get: (st) => Math.max(65.0, Math.min(89.2, st.seg.rla1)),
        set: (st, v) => {
          const rv = Number(v.toFixed(1));
          st.seg.rla1 = rv;
          st.seg.rla2 = rv;
        },
        fmt: (v) => fmtLatHemi(v, 1),
      },
    },
    maritime: {
      mode: "segment",
      ellipsoid: "wgs84",
      note: "Norfolk \u2192 Southampton: constant-compass rhumb line vs. shortest WGS84 geodesic with live great-circle savings.",
      seg: { gla1: 36.85, glo1: -76.29, gla2: 50.80, glo2: -1.09, rla1: 36.85, rlo1: -76.29, rla2: 50.80, rlo2: -1.09 },
      unb: { gla: 36.85, glo: -76.29, gazi: 49.4616, rla: 36.85, rlo: -76.29, razi: 75.53 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      view: { lat: 44, lon: -38, zoom: 1.35 },
      hero: {
        label: "Dest Lat",
        min: 10.0, max: 72.0, step: 0.2, periodSec: 7.5,
        get: (st) => Math.max(10.0, Math.min(72.0, st.seg.gla2)),
        set: (st, v) => {
          const rv = Number(v.toFixed(2));
          st.seg.gla2 = rv;
          st.seg.rla2 = rv;
        },
        fmt: (v) => fmtLatHemi(v, 1),
      },
    },
    orbit: {
      family: "geod_rhumb",
      mode: "within",
      ellipsoid: "wgs84",
      note: "Full orbit + precession (45,000 km \u2248 1.12 laps): WGS84 shifts lap-2 crossing #4 ~1\u00B0 west of #1; Sphere repeats #1.",
      seg: { gla1: 0, glo1: 0, gla2: 45, glo2: 90, rla1: 10, rlo1: -90, rla2: 10, rlo2: 90 },
      unb: { gla: 0, glo: 0, gazi: 45, rla: 10, rlo: 0, razi: 82 },
      range: { sMinKm: 0, sMaxKm: 45000, maxHits: 16 },
      view: { lat: 18, lon: 45, zoom: 1.0 },
      hero: {
        label: "Rhumb Course",
        min: 55.0, max: 89.0, step: 0.2, periodSec: 8.0,
        get: (st) => Math.max(55.0, Math.min(89.0, st.unb.razi)),
        set: (st, v) => { st.unb.razi = Number(v.toFixed(1)); },
        fmt: (v) => cleanZero(v, 0.05).toFixed(1) + "\u00B0",
      },
    },
    two_geod: {
      family: "two_geod",
      mode: "within",
      ellipsoid: "wgs84",
      note: "Search-free v1.2.0 two-geodesic solver: integer pass interlacing finds all crossings within 60,000 km without iteration.",
      seg: { gla1: -35, glo1: -65, gla2: 40, glo2: 65, rla1: 35, rlo1: -60, rla2: -35, rlo2: 60 },
      unb: { gla: 0, glo: 0, gazi: 45, rla: 0, rlo: 2, razi: 315 },
      range: { sMinKm: 0, sMaxKm: 60000, maxHits: 16 },
      view: { lat: 12, lon: 10, zoom: 1.0 },
      hero: {
        label: "Geod 2 Azimuth",
        min: 275.0, max: 355.0, step: 0.5, periodSec: 8.0,
        get: (st) => Math.max(275.0, Math.min(355.0, st.unb.razi)),
        set: (st, v) => { st.unb.razi = Number(v.toFixed(1)); },
        fmt: (v) => cleanZero(v, 0.05).toFixed(1) + "\u00B0",
      },
    },
    karney: {
      family: "karney",
      mode: "karney",
      ellipsoid: "wgs84",
      note: "Karney (2024) conjecture (Lean 4 proved for b/a \u2264 2): slide b/a past 2.0 (f < \u22121) to see off-segment crossing R beat Q.",
      seg: { gla1: 15, glo1: 0, gla2: -10, glo2: 90, rla1: 15, rlo1: 0, rla2: 20, rlo2: -90 },
      unb: { gla: 15, glo: 0, gazi: 120, rla: 15, rlo: 0, razi: 290 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      karney: { ba: 2.5, latQ: 15.0, lonQ: 0.0, azi1: 120.0, azi2: -70.0, frac: 0.9955 },
      view: { lat: 8, lon: 50, zoom: 1.0 },
      hero: {
        label: "Axis Ratio b/a",
        min: 1.0, max: 2.5, step: 0.01, periodSec: 9.0,
        get: (st) => Math.max(1.0, Math.min(2.5, st.karney.ba)),
        set: (st, v) => {
          st.karney.ba = Number(v.toFixed(3));
          st.view.c = st.karney.ba;
        },
        fmt: (v) => v.toFixed(2) + "\u00D7",
      },
    },
    cpa: {
      family: "cpa",
      mode: "cpa",
      ellipsoid: "wgs84",
      note: "WGS84 Closest Point of Approach: two trans-Atlantic aircraft on crossing geodesics — press Play to fly through exact CPA lock.",
      seg: { gla1: 40.7, glo1: -74.0, gla2: 50.0, glo2: -20.0, rla1: 51.5, rlo1: -0.1, rla2: 45.0, rlo2: -55.0 },
      unb: { gla: 40.7, glo: -74.0, gazi: 58.0, rla: 51.5, rlo: -0.1, razi: 278.0 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      cpa: { lat1: 40.7, lon1: -74.0, azi1: 58.0, v1: 250.0, lat2: 51.5, lon2: -0.1, azi2: 278.0, v2: 240.0, tMaxMin: 420.0, tMin: 120.0 },
      view: { lat: 47, lon: -38, zoom: 1.48 },
      hero: {
        label: "Elapsed Time",
        min: 0.0, max: 420.0, step: 1.0, periodSec: 9.0,
        get: (st) => Math.max(0.0, Math.min(st.cpa.tMaxMin, st.cpa.tMin)),
        set: (st, v) => { st.cpa.tMin = Number(Math.max(0, Math.min(st.cpa.tMaxMin, v)).toFixed(1)); },
        fmt: (v) => {
          const tot = Math.round(v);
          const h = Math.floor(tot / 60);
          const m = tot % 60;
          return h > 0 ? h + "h " + String(m).padStart(2, "0") + "m" : m + " min";
        },
      },
    },
    los: {
      family: "los",
      mode: "los",
      ellipsoid: "wgs84",
      note: "3-D Horizon & Line-of-Sight: sweep Observer Altitude h\u2081 across ~412 km (ISS orbit) as the 3-D chord clears Earth\u2019s curvature.",
      seg: { gla1: 40.7, glo1: -74.0, gla2: 18.5, glo2: -66.1, rla1: 40.7, rlo1: -74.0, rla2: 18.5, rlo2: -66.1 },
      unb: { gla: 40.7, glo: -74.0, gazi: 160.6, rla: 18.5, rlo: -66.1, razi: 340.0 },
      range: { sMinKm: 0, sMaxKm: 40000, maxHits: 12 },
      los: { lat1: 40.7, lon1: -74.0, h1Km: 420.0, lat2: 18.5, lon2: -66.1, h2Km: 10.0 },
      view: { lat: 28, lon: -65, zoom: 1.38 },
      hero: {
        label: "Obs Alt h\u2081",
        min: 10.0, max: 1000.0, step: 2.0, periodSec: 9.0,
        get: (st) => Math.max(10.0, Math.min(1000.0, st.los.h1Km)),
        set: (st, v) => { st.los.h1Km = Number(v.toFixed(1)); },
        fmt: (v) => Math.round(v).toLocaleString("en-US") + " km",
      },
    },
  };

  const FALLBACK_HERO = {
    segment: {
      label: "Rhumb End Lat",
      min: -80, max: 80, step: 0.5, periodSec: 8.0,
      get: (st) => Math.max(-80, Math.min(80, st.seg.rla2)),
      set: (st, v) => { st.seg.rla2 = Number(v.toFixed(1)); },
      fmt: (v) => fmtLatHemi(v, 1),
    },
    unbounded: {
      label: "Rhumb Lat",
      min: -75, max: 75, step: 0.2, periodSec: 8.0,
      get: (st) => Math.max(-75, Math.min(75, st.unb.rla)),
      set: (st, v) => { st.unb.rla = Number(v.toFixed(2)); },
      fmt: (v) => fmtLatHemi(v, 1),
    },
  };

  function cleanZero(v, eps) {
    if (!Number.isFinite(v)) return v;
    return Math.abs(v) < (eps === undefined ? 1e-12 : eps) ? 0.0 : v;
  }

  function wrapLon(lon) {
    const w = ((((lon + 180.0) % 360.0) + 360.0) % 360.0) - 180.0;
    return cleanZero(w, 1e-12);
  }

  function wrap360(deg) {
    const w = ((deg % 360.0) + 360.0) % 360.0;
    return cleanZero(w >= 360.0 ? 0.0 : w, 1e-12);
  }

  function shortestLonDelta(fromLon, toLon) {
    return ((((toLon - fromLon) + 540.0) % 360.0) + 360.0) % 360.0 - 180.0;
  }

  function fmtLatHemi(lat, dec) {
    if (!Number.isFinite(lat)) return "\u2014";
    const d = dec === undefined ? 1 : dec;
    const eps = 0.5 * Math.pow(10, -d);
    const c = cleanZero(lat, eps);
    return Math.abs(c).toFixed(d) + "\u00B0" + (c >= 0 ? "N" : "S");
  }

  function fmtLonHemi(lon, dec) {
    if (!Number.isFinite(lon)) return "\u2014";
    const d = dec === undefined ? 1 : dec;
    const eps = 0.5 * Math.pow(10, -d);
    const c = cleanZero(lon, eps);
    return Math.abs(c).toFixed(d) + "\u00B0" + (c >= 0 ? "E" : "W");
  }

  function fmtDist(m) {
    if (!Number.isFinite(m)) return "\u2014";
    const abs = Math.abs(m);
    if (abs >= 1e9) {
      const val = cleanZero(m / 1e9, 0.005);
      return val.toFixed(2) + " M km";
    }
    if (abs >= 1e3) {
      const val = cleanZero(m / 1e3, 0.05);
      return val.toLocaleString("en-US", {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      }) + " km";
    }
    return cleanZero(m, 0.05).toFixed(1) + " m";
  }

  function fmtKmNum(m) {
    const val = cleanZero(m / 1e3, 0.05);
    return val.toLocaleString("en-US", {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
  }

  function fmtDeg(d) {
    if (!Number.isFinite(d)) return "\u2014";
    return cleanZero(d, 5e-7).toFixed(6);
  }

  function fmtGap(m) {
    if (!Number.isFinite(m)) return "\u2014";
    const c = Math.abs(m);
    const nm = c * 1e9;
    if (nm < 1000) return cleanZero(nm, 0.005).toFixed(2) + " nm";
    if (nm < 1e6) return cleanZero(nm / 1e3, 0.005).toFixed(2) + " \u00B5m";
    return cleanZero(c * 1e3, 0.0005).toFixed(3) + " mm";
  }

  function fmtGapHtml(m) {
    if (!Number.isFinite(m)) return "\u2014";
    const c = Math.abs(m);
    const nm = c * 1e9;
    if (nm < 1000) return cleanZero(nm, 0.005).toFixed(2) + ' <span class="dex-unit">nm</span>';
    if (nm < 1e6) return cleanZero(nm / 1e3, 0.005).toFixed(2) + ' <span class="dex-unit">\u00B5m</span>';
    return cleanZero(c * 1e3, 0.0005).toFixed(3) + ' <span class="dex-unit">mm</span>';
  }

  function fmtDistHtml(m) {
    if (!Number.isFinite(m)) return "\u2014";
    const abs = Math.abs(m);
    if (abs >= 1e9) {
      const val = cleanZero(m / 1e9, 0.005);
      return val.toFixed(2) + ' <span class="dex-unit">M km</span>';
    }
    if (abs >= 1e3) {
      const val = cleanZero(m / 1e3, 0.05);
      return val.toLocaleString("en-US", {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      }) + ' <span class="dex-unit">km</span>';
    }
    return cleanZero(m, 0.05).toFixed(1) + ' <span class="dex-unit">m</span>';
  }

  function fmtTimeHtml(us) {
    if (!Number.isFinite(us)) return "\u2014";
    if (us < 1.0) return '&lt; 1.0 <span class="dex-unit">\u00B5s</span>';
    if (us < 1000) return us.toFixed(1) + ' <span class="dex-unit">\u00B5s</span>';
    return (us / 1000).toFixed(2) + ' <span class="dex-unit">ms</span>';
  }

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
        // Warm up WASM JIT paths before the first timed solve so initial paint reports steady-state latency
        const wa = ELLIPSOIDS.wgs84.a;
        const wf = ELLIPSOIDS.wgs84.f;
        for (let i = 0; i < 4; i++) {
          ex.dromic_geodesic_rhumb_segment_intersections(wa, wf, -45, -70, 45, 70, -50, -70, 50, 70);
          ex.dromic_geodesic_rhumb_intersect(wa, wf, 0, 0, 70, 25, 0, 90.001);
          ex.dromic_geodesic_rhumb_intersections_within(wa, wf, 0, 0, 45, 44.5, 0, 90, 0, 4e7, 12);
        }
        if (ex.dromic_geodesic_intersections_within) {
          ex.dromic_geodesic_intersections_within(0, 0, 45, 0, 2, 315, 0, 6e7, 0, 6e7, 0, 16);
        }
        if (ex.dromic_karney_demo) {
          ex.dromic_karney_demo(2.5, 15, 0, 120, -70, 0.9955);
        }
        if (ex.dromic_cpa_demo) {
          ex.dromic_cpa_demo(40.7, -74, 58, 250, 51.5, -0.1, 278, 240, 25200, 7200, 0);
        }
        if (ex.dromic_los_demo) {
          ex.dromic_los_demo(wa, wf, 40.7, -74, 420000, 18.5, -66.1, 10000);
          ex.dromic_horizon_ring(wa, wf, 40.7, -74, 420000, 32);
        }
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

  function getEarthLand() {
    if (!window.__dromicEarthLandPromise) {
      window.__dromicEarthLandPromise = (async () => {
        const candidates = [
          new URL("../assets/earth_land.json", window.location.href).href,
          new URL("./assets/earth_land.json", window.location.href).href,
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
        if (!resp) return null;
        const rawRings = await resp.json();
        const deg2rad = Math.PI / 180.0;
        const rings = [];
        for (let r = 0; r < rawRings.length; r++) {
          const flat = rawRings[r];
          const count = flat.length >> 1;
          const latLon = new Float32Array(flat.length);
          const gPts = [];
          for (let i = 0; i < count; i++) {
            const lo = flat[2 * i];
            const la = flat[2 * i + 1];
            latLon[2 * i] = lo;
            latLon[2 * i + 1] = la;
            if (la > -89.4) {
              const loR = lo * deg2rad;
              const laR = la * deg2rad;
              const cla = Math.cos(laR);
              const ux = cla * Math.sin(loR);
              const uy = Math.sin(laR);
              const uz = cla * Math.cos(loR);
              if (
                gPts.length === 0 ||
                Math.abs(gPts[gPts.length - 3] - ux) +
                  Math.abs(gPts[gPts.length - 2] - uy) +
                  Math.abs(gPts[gPts.length - 1] - uz) > 1e-6
              ) {
                gPts.push(ux, uy, uz);
              }
            }
          }
          // Drop duplicate closing vertex on the 3D sphere ring
          if (
            gPts.length >= 6 &&
            Math.abs(gPts[0] - gPts[gPts.length - 3]) +
              Math.abs(gPts[1] - gPts[gPts.length - 2]) +
              Math.abs(gPts[2] - gPts[gPts.length - 1]) < 1e-5
          ) {
            gPts.length -= 3;
          }
          rings.push({
            count,
            latLon,
            gCount: gPts.length / 3,
            globeXyz: new Float32Array(gPts),
          });
        }
        return rings;
      })().catch(() => null);
    }
    return window.__dromicEarthLandPromise;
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

  function inverseIsometricLat(psi, f) {
    const e2 = f * (2.0 - f);
    let phi = Math.atan(Math.sinh(psi));
    const maxPhi = (84.5 * Math.PI) / 180.0;
    for (let i = 0; i < 6; i++) {
      phi = Math.max(-maxPhi, Math.min(maxPhi, phi));
      const s = Math.sin(phi);
      const c = Math.cos(phi);
      let cur = Math.asinh(s / c);
      if (e2 > 0.0) {
        const e = Math.sqrt(e2);
        cur -= e * Math.atanh(e * s);
      } else if (e2 < 0.0) {
        const et = Math.sqrt(-e2);
        cur += et * Math.atan(et * s);
      }
      const dpsi = (1.0 - e2) / (c * (1.0 - e2 * s * s));
      const step = (cur - psi) / dpsi;
      phi -= step;
      if (Math.abs(step) < 1e-13) break;
    }
    return Math.max(-82.0, Math.min(82.0, (phi * 180.0) / Math.PI));
  }

  function clairautMaxLatDeg(lat1Deg, azi1Deg, f) {
    const phi1 = (Math.max(-89.9999, Math.min(89.9999, lat1Deg)) * Math.PI) / 180.0;
    const beta1 = Math.atan((1.0 - f) * Math.tan(phi1));
    const salp0 = Math.abs(Math.cos(beta1) * Math.sin((azi1Deg * Math.PI) / 180.0));
    const betaMax = Math.acos(Math.min(1.0, salp0));
    const phiMax = Math.atan(Math.tan(betaMax) / (1.0 - f));
    return (phiMax * 180.0) / Math.PI;
  }

  function benchCall(fn, budgetMs) {
    const capMs = budgetMs || 2.5;
    const t0 = performance.now();
    let res = fn();
    let iters = 1;
    while (iters < 2000 && performance.now() - t0 < capMs) {
      res = fn();
      iters++;
    }
    const elapsedUs = ((performance.now() - t0) * 1000.0) / iters;
    return { res, us: elapsedUs };
  }

  function initExplorer() {
    const root = document.getElementById("dromic-explorer");
    if (!root || root.dataset.bound === "1") return;
    root.dataset.bound = "1";

    const presetBtns = Array.from(root.querySelectorAll(".dex-preset-pill"));
    const tabBtns = Array.from(root.querySelectorAll(".dex-tab"));
    const ellBtns = Array.from(root.querySelectorAll(".dex-ell-chip"));
    const badgeEl = document.getElementById("dex-wasm-badge");
    const badgeTextEl = badgeEl.querySelector(".dex-badge-text");
    const noteEl = document.getElementById("dex-note");
    const globeStage = document.getElementById("dex-globe-stage");
    const mercStage = document.getElementById("dex-merc-stage");
    const globeCanvas = document.getElementById("dex-globe");
    const mercCanvas = document.getElementById("dex-mercator");
    const globeTipEl = document.getElementById("dex-globe-tip");
    const mercTipEl = document.getElementById("dex-merc-tip");
    const shapeBadgeEl = document.getElementById("dex-shape-callout");
    const spiralBadgeEl = document.getElementById("dex-spiral-callout");
    const globeAngleEl = document.getElementById("dex-globe-angle");
    const mercBandEl = document.getElementById("dex-merc-band");
    const ellBadgeEl = document.getElementById("dex-ell-badge");
    const landToggleBtn = document.getElementById("dex-land-toggle");
    const playBtn = document.getElementById("dex-play-btn");
    const playIcoEl = document.getElementById("dex-play-ico");
    const playLblEl = document.getElementById("dex-play-lbl");
    const heroLabelEl = document.getElementById("dex-hero-label");
    const heroSliderEl = document.getElementById("dex-hero-slider");
    const heroValEl = document.getElementById("dex-hero-val");
    const ftToggleBtn = document.getElementById("dex-finetune-toggle");
    const ftDotEl = document.getElementById("dex-ft-dot");
    const ftDrawerEl = document.getElementById("dex-finetune-drawer");
    const resetBtn = document.getElementById("dex-reset-btn");
    const geodCtrlEl = document.getElementById("dex-ctrl-geod");
    const rhumbCtrlEl = document.getElementById("dex-ctrl-rhumb");
    const rangeWrapEl = document.getElementById("dex-range-wrap");
    const rangeCtrlEl = document.getElementById("dex-ctrl-range");
    const modeGroupEl = document.getElementById("dex-mode-group");
    const ellGroupEl = document.getElementById("dex-ell-group");
    const ctrlTitle1El = document.getElementById("dex-ctrl-title-1");
    const ctrlTitle2El = document.getElementById("dex-ctrl-title-2");
    const ctrlTitleRangeEl = document.getElementById("dex-ctrl-title-range");
    const leg1LblEl = document.getElementById("dex-leg-1-lbl");
    const leg2LblEl = document.getElementById("dex-leg-2-lbl");
    const legHitLblEl = document.getElementById("dex-leg-hit-lbl");
    const legBandEl = document.getElementById("dex-leg-band");
    const thS1El = document.getElementById("dex-th-s1");
    const thS2El = document.getElementById("dex-th-s2");
    const thGapEl = document.getElementById("dex-th-gap");
    const stLbl1El = document.getElementById("dex-st-lbl-1");
    const stLbl2El = document.getElementById("dex-st-lbl-2");
    const hitsBodyEl = document.getElementById("dex-hits-body");
    const stCountEl = document.getElementById("dex-st-count");
    const stGapEl = document.getElementById("dex-st-gap");
    const stTimeEl = document.getElementById("dex-st-time");
    const stExtraLblEl = document.getElementById("dex-st-extra-lbl");
    const stExtraEl = document.getElementById("dex-st-extra");
    const copyBtn = document.getElementById("dex-copy-py");
    const copyIcoEl = document.getElementById("dex-copy-ico");
    const copyLblEl = document.getElementById("dex-copy-label");

    const SVG_PLAY = '<svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor"><path d="M4.6 3.1a.7.7 0 0 1 1.05-.6l7.5 4.9a.7.7 0 0 1 0 1.2l-7.5 4.9a.7.7 0 0 1-1.05-.6V3.1Z"/></svg>';
    const SVG_PAUSE = '<svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor"><rect x="3.5" y="2.8" width="3.2" height="10.4" rx="1"/><rect x="9.3" y="2.8" width="3.2" height="10.4" rx="1"/></svg>';
    const SVG_COPY = '<svg class="dex-ico" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="5.5" y="2.2" width="8.3" height="9.6" rx="1.5"/><path d="M10.5 11.8v.7a1.5 1.5 0 0 1-1.5 1.5H3.7a1.5 1.5 0 0 1-1.5-1.5V5.7a1.5 1.5 0 0 1 1.5-1.5h1.8"/></svg>';
    const SVG_CHECK = '<svg class="dex-ico" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 8.4l3 3L12.8 4.8"/></svg>';

    const VISUAL_FLATTEN_EXAG = 15.0;
    function targetVisualC(ellKey) {
      if (state && state.family === "karney") {
        return state.karney.ba;
      }
      const f = (ELLIPSOIDS[ellKey] || ELLIPSOIDS.wgs84).f;
      if (state && state.family === "los") {
        return 1.0 - f;
      }
      const fVis = Math.max(-0.22, Math.min(0.22, f * VISUAL_FLATTEN_EXAG));
      return 1.0 - fVis;
    }

    let wasm = null;
    let earthLand = null;
    let state = {
      presetKey: "trans_eq",
      family: "geod_rhumb",
      mode: "segment",
      ellKey: "wgs84",
      showLand: true,
      seg: { ...PRESETS.trans_eq.seg },
      unb: { ...PRESETS.trans_eq.unb },
      range: { ...PRESETS.trans_eq.range },
      karney: { ...PRESETS.karney.karney },
      cpa: { ...PRESETS.cpa.cpa },
      los: { ...PRESETS.los.los },
      view: { ...PRESETS.trans_eq.view, c: 1.0 - Math.max(-0.22, Math.min(0.22, ELLIPSOIDS.wgs84.f * VISUAL_FLATTEN_EXAG)) },
      selectedHit: -1,
      lastResult: null,
    };

    let hover = {
      active: false,
      source: null,
      lat: 0,
      lon: 0,
      hitIdx: -1,
      epId: null,
      px: 0,
      py: 0,
    };

    let globeGeom = { cx: 260, cy: 193, R: 165, Rx: 165, Ry: 165, c: 1.0, K: 1.0 };
    let mercGeom = { w: 520, h: 386, pad: { l: 42, r: 14, t: 16, b: 26 }, pw: 464, ph: 344, psiLim: 2.6, f: 0 };

    let globeAnim = null;
    let shapeAnim = null;
    let playAnim = { running: false, raf: 0, lastTs: 0, dir: 1, val: 0 };
    let globeDrag = null;
    let pinDrag = null;
    let sliderBindings = [];
    let unbDirtySinceSeg = false;

    function activeHeroSpec() {
      if (state.family === "cpa") {
        return { ...PRESETS.cpa.hero, max: Math.max(30, state.cpa.tMaxMin) };
      }
      if (state.family === "los") return PRESETS.los.hero;
      const p = PRESETS[state.presetKey];
      const pFam = (p && p.family) || "geod_rhumb";
      if (p && pFam === state.family && p.mode === state.mode && p.hero) return p.hero;
      if (state.family === "karney") return PRESETS.karney.hero;
      if (state.family === "two_geod") {
        if (state.mode === "segment") {
          return {
            label: "Geod 2 End Lat",
            min: -80, max: 80, step: 0.5, periodSec: 8.0,
            get: (st) => Math.max(-80, Math.min(80, st.seg.rla2)),
            set: (st, v) => { st.seg.rla2 = Number(v.toFixed(1)); },
            fmt: (v) => fmtLatHemi(v, 1),
          };
        }
        return PRESETS.two_geod.hero;
      }
      return state.mode === "segment" ? FALLBACK_HERO.segment : FALLBACK_HERO.unbounded;
    }

    function isCustomized() {
      const p = PRESETS[state.presetKey];
      if (!p) return false;
      const pFam = p.family || "geod_rhumb";
      if (state.family !== pFam || state.mode !== p.mode) return true;
      if (state.family === "karney") {
        const pk = p.karney || PRESETS.karney.karney;
        for (const k of Object.keys(pk)) {
          if (Math.abs(state.karney[k] - pk[k]) > 1e-4) return true;
        }
        return false;
      }
      if (state.family === "cpa") {
        const pc = p.cpa || PRESETS.cpa.cpa;
        for (const k of Object.keys(pc)) {
          if (Math.abs(state.cpa[k] - pc[k]) > 1e-4) return true;
        }
        return false;
      }
      if (state.family === "los") {
        if (state.ellKey !== p.ellipsoid) return true;
        const pl = p.los || PRESETS.los.los;
        for (const k of Object.keys(pl)) {
          if (Math.abs(state.los[k] - pl[k]) > 1e-4) return true;
        }
        return false;
      }
      if (state.ellKey !== p.ellipsoid) return true;
      for (const k of Object.keys(p.seg)) {
        if (Math.abs(state.seg[k] - p.seg[k]) > 1e-4) return true;
      }
      for (const k of Object.keys(p.unb)) {
        if (Math.abs(state.unb[k] - p.unb[k]) > 1e-4) return true;
      }
      if (state.mode === "within") {
        for (const k of Object.keys(p.range)) {
          if (Math.abs(state.range[k] - p.range[k]) > 1e-4) return true;
        }
      }
      return false;
    }

    function isEarthLike() {
      if (state.family === "karney") return false;
      if (state.family === "cpa") return true;
      return state.ellKey === "wgs84" || state.ellKey === "sphere";
    }

    function updateStatusChrome() {
      const isKarney = state.family === "karney";
      const isTwoGeod = state.family === "two_geod";
      const isCpa = state.family === "cpa";
      const isLos = state.family === "los";
      const ell = ELLIPSOIDS[state.ellKey];
      if (isKarney) {
        const ba = state.karney.ba;
        const f = 1.0 - ba;
        ellBadgeEl.textContent = "b/a = " + ba.toFixed(2) + " (f = " + (f < 0 ? "\u2212" : "") + Math.abs(f).toFixed(2) + ")";
        ellBadgeEl.classList.toggle("is-custom", true);
      } else {
        ellBadgeEl.textContent = ell.short;
        ellBadgeEl.classList.toggle("is-custom", state.ellKey !== "wgs84");
      }
      const earthOk = isEarthLike();
      landToggleBtn.disabled = !earthOk;
      landToggleBtn.classList.toggle("is-on", earthOk && state.showLand);
      landToggleBtn.setAttribute("aria-pressed", earthOk && state.showLand ? "true" : "false");
      landToggleBtn.title = earthOk
        ? "Toggle Natural Earth 110m coastlines"
        : isKarney
          ? "Earth coastlines hidden on variable-flattening Karney ellipsoid"
          : "Earth coastlines hidden on non-Earth ellipsoid (" + ell.name + ")";

      if (isKarney) {
        leg1LblEl.textContent = "Segment 1";
        leg2LblEl.textContent = "Segment 2";
        legHitLblEl.textContent = "Crossings Q / R";
        legBandEl.hidden = true;
        thS1El.innerHTML = "Geodesic 1 s<sub>1</sub> (&times; a)";
        thS2El.innerHTML = "Geodesic 2 s<sub>2</sub> (&times; a)";
        thGapEl.textContent = "Midpoint Cost";
        stLbl1El.textContent = "Karney Conjecture";
        stLbl2El.textContent = "Midpoint Cost Q vs R";
      } else if (isCpa) {
        leg1LblEl.textContent = "Craft 1 Track";
        leg2LblEl.textContent = "Craft 2 Track";
        legHitLblEl.textContent = "CPA Lock";
        legBandEl.hidden = true;
        thS1El.textContent = "Arc Flown";
        thS2El.textContent = "Separation";
        thGapEl.textContent = "Rate / State";
        stLbl1El.textContent = "Min Separation (CPA)";
        stLbl2El.textContent = "Time to CPA";
      } else if (isLos) {
        leg1LblEl.textContent = "Ground Track";
        leg2LblEl.textContent = "Horizon Footprint";
        legHitLblEl.textContent = "3D LOS / Pierce";
        legBandEl.hidden = true;
        thS1El.textContent = "Altitude";
        thS2El.textContent = "Slant / Ground";
        thGapEl.textContent = "Look / Status";
        stLbl1El.textContent = "Line-of-Sight";
        stLbl2El.textContent = "Min Clearance";
      } else if (isTwoGeod) {
        leg1LblEl.textContent = "Geodesic 1";
        leg2LblEl.textContent = "Geodesic 2";
        legHitLblEl.textContent = "Crossing";
        legBandEl.hidden = false;
        thS1El.innerHTML = "Geodesic 1 Arc s<sub>1</sub>";
        thS2El.innerHTML = "Geodesic 2 Arc s<sub>2</sub>";
        thGapEl.textContent = "Curve Gap";
        stLbl1El.textContent = "Crossings Found";
        stLbl2El.textContent = "Max Curve Gap";
      } else {
        leg1LblEl.textContent = "Geodesic";
        leg2LblEl.textContent = "Loxodrome";
        legHitLblEl.textContent = "Crossing";
        legBandEl.hidden = false;
        thS1El.innerHTML = "Geodesic Arc s<sub>g</sub>";
        thS2El.innerHTML = "Rhumb Arc s<sub>r</sub>";
        thGapEl.textContent = "Curve Gap";
        stLbl1El.textContent = "Crossings Found";
        stLbl2El.textContent = "Max Curve Gap";
      }
      modeGroupEl.hidden = false;
      ellGroupEl.hidden = false;

      ftDotEl.classList.toggle("active", isCustomized());
      for (const b of presetBtns) {
        const on = b.dataset.preset === state.presetKey;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      }
      for (const b of ellBtns) {
        const disabled = isKarney || ((isTwoGeod || isCpa) && b.dataset.ell !== "wgs84");
        const on = !isKarney && b.dataset.ell === state.ellKey;
        b.disabled = disabled;
        b.title = isKarney
          ? "Controlled by the Axis Ratio b/a slider in Karney Conjecture mode"
          : (isCpa && disabled
            ? "WGS84 Closest Point of Approach solver runs on WGS84"
            : (disabled ? "Two-geodesic search-free WASM solver runs on WGS84" : ""));
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      }
      const modeLocked = isKarney || isCpa || isLos;
      for (const b of tabBtns) {
        const on = !modeLocked && b.dataset.mode === state.mode;
        b.disabled = modeLocked;
        b.title = isKarney
          ? "Fixed in Karney Conjecture mode"
          : isCpa
            ? "Fixed in Closest Point of Approach mode"
            : isLos
              ? "Fixed in 3-D Horizon & LOS mode"
              : "";
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      }
    }

    function updateHeroTrack(val, spec) {
      const span = spec.max - spec.min;
      const pct = span > 0 ? Math.max(0, Math.min(100, ((val - spec.min) / span) * 100)) : 0;
      heroSliderEl.style.setProperty("--dex-pct", pct.toFixed(2) + "%");
    }

    function syncHeroControl() {
      const h = activeHeroSpec();
      const val = h.get(state);
      heroLabelEl.textContent = h.label;
      heroSliderEl.min = String(h.min);
      heroSliderEl.max = String(h.max);
      heroSliderEl.step = String(h.step);
      heroSliderEl.value = String(val);
      heroValEl.textContent = h.fmt(val);
      updateHeroTrack(val, h);
      playAnim.val = val;
    }

    function syncFineTuneInputs() {
      for (const bind of sliderBindings) {
        const raw = bind.targetObj[bind.key];
        const v = cleanZero(raw, 1e-9);
        const s = String(v);
        if (bind.rng.value !== s) bind.rng.value = s;
        if (document.activeElement !== bind.num && bind.num.value !== s) {
          bind.num.value = s;
        }
      }
    }

    function stopPlay() {
      if (!playAnim.running) return;
      playAnim.running = false;
      if (playAnim.raf) cancelAnimationFrame(playAnim.raf);
      playAnim.raf = 0;
      playBtn.classList.remove("is-playing");
      playBtn.setAttribute("aria-pressed", "false");
      playIcoEl.innerHTML = SVG_PLAY;
      playLblEl.textContent = "Play";
      if (state.lastResult) recomputeAndDraw(false);
    }

    function startPlay() {
      if (!wasm) return;
      const h = activeHeroSpec();
      playAnim.running = true;
      playAnim.lastTs = performance.now();
      playAnim.val = h.get(state);
      if (playAnim.val >= h.max - (h.max - h.min) * 0.02) playAnim.dir = -1;
      else if (playAnim.val <= h.min + (h.max - h.min) * 0.02) playAnim.dir = 1;
      playBtn.classList.add("is-playing");
      playBtn.setAttribute("aria-pressed", "true");
      playIcoEl.innerHTML = SVG_PAUSE;
      playLblEl.textContent = "Pause";

      const tick = (now) => {
        if (!playAnim.running || !root.isConnected) {
          stopPlay();
          return;
        }
        const dt = Math.min(0.06, Math.max(0.001, (now - playAnim.lastTs) / 1000.0));
        playAnim.lastTs = now;
        const spec = activeHeroSpec();
        const span = spec.max - spec.min;
        const speed = span / (spec.periodSec || 7.5);
        let next = playAnim.val + playAnim.dir * speed * dt;
        if (next >= spec.max) {
          next = spec.max;
          playAnim.dir = -1;
        } else if (next <= spec.min) {
          next = spec.min;
          playAnim.dir = 1;
        }
        playAnim.val = next;
        spec.set(state, next);
        heroSliderEl.value = String(next);
        heroValEl.textContent = spec.fmt(next);
        updateHeroTrack(next, spec);
        state.selectedHit = -1;
        syncFineTuneInputs();
        updateStatusChrome();
        recomputeAndDraw(true);
        playAnim.raf = requestAnimationFrame(tick);
      };
      playAnim.raf = requestAnimationFrame(tick);
    }

    function cancelGlobeAnim() {
      if (globeAnim) {
        cancelAnimationFrame(globeAnim.raf);
        globeAnim = null;
      }
    }

    function cancelShapeAnim() {
      if (shapeAnim) {
        cancelAnimationFrame(shapeAnim.raf);
        shapeAnim = null;
      }
    }

    function animateShapeTo(goalC, durationMs) {
      cancelShapeAnim();
      const dur = durationMs === undefined ? 280 : durationMs;
      const startC = Number.isFinite(state.view.c) ? state.view.c : 1.0;
      const dC = goalC - startC;
      if (dur <= 0 || Math.abs(dC) < 1e-4) {
        state.view.c = goalC;
        if (state.lastResult) drawGlobe(state.lastResult);
        return;
      }
      let t0 = null;
      const step = (now) => {
        if (!root.isConnected) {
          cancelShapeAnim();
          return;
        }
        if (t0 === null) t0 = now;
        const p = Math.min(1, Math.max(0, (now - t0) / dur));
        const ease = 1 - Math.pow(1 - p, 3);
        state.view.c = startC + dC * ease;
        if (state.lastResult) drawGlobe(state.lastResult);
        if (p < 1) {
          shapeAnim = { raf: requestAnimationFrame(step) };
        } else {
          shapeAnim = null;
        }
      };
      shapeAnim = { raf: requestAnimationFrame(step) };
    }

    function animateGlobeTo(targetLat, targetLon, targetZoom, durationMs) {
      cancelGlobeAnim();
      const dur = durationMs === undefined ? 420 : durationMs;
      const goalLat = Math.max(-88, Math.min(88, targetLat));
      const goalLon = wrapLon(targetLon);
      const goalZoom = Math.max(0.75, Math.min(3.5, targetZoom));
      const startLat = state.view.lat;
      const startLon = state.view.lon;
      const startZoom = state.view.zoom;
      const dLat = goalLat - startLat;
      const dLon = shortestLonDelta(startLon, goalLon);
      const dZoom = goalZoom - startZoom;

      if (dur <= 0 || (Math.abs(dLat) < 0.04 && Math.abs(dLon) < 0.04 && Math.abs(dZoom) < 0.004)) {
        state.view.lat = goalLat;
        state.view.lon = goalLon;
        state.view.zoom = goalZoom;
        if (state.lastResult) drawGlobe(state.lastResult);
        return;
      }

      let t0 = null;
      const step = (now) => {
        if (!root.isConnected) {
          cancelGlobeAnim();
          return;
        }
        if (t0 === null) t0 = now;
        const p = Math.min(1, Math.max(0, (now - t0) / dur));
        const ease = 1 - Math.pow(1 - p, 3);
        state.view.lat = startLat + dLat * ease;
        state.view.lon = wrapLon(startLon + dLon * ease);
        state.view.zoom = startZoom + dZoom * ease;
        if (state.lastResult) drawGlobe(state.lastResult);
        if (p < 1) {
          globeAnim = { raf: requestAnimationFrame(step) };
        } else {
          globeAnim = null;
        }
      };
      globeAnim = { raf: requestAnimationFrame(step) };
    }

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
        rng.value = String(cleanZero(targetObj[sp.key], 1e-9));
        const num = document.createElement("input");
        num.type = "number";
        num.min = String(sp.min);
        num.max = String(sp.max);
        num.step = String(sp.numStep || sp.step);
        num.value = String(cleanZero(targetObj[sp.key], 1e-9));

        const sync = (val, interactive) => {
          const v = Number(val);
          if (!Number.isFinite(v)) return;
          stopPlay();
          const clamped = cleanZero(Math.max(sp.min, Math.min(sp.max, v)), 1e-9);
          targetObj[sp.key] = clamped;
          if (targetObj === state.unb) unbDirtySinceSeg = true;
          if (state.family === "karney" && sp.key === "ba") {
            state.view.c = clamped;
          }
          rng.value = String(clamped);
          num.value = String(clamped);
          state.selectedHit = -1;
          syncHeroControl();
          updateStatusChrome();
          recomputeAndDraw(interactive);
        };
        rng.addEventListener("input", () => sync(rng.value, true));
        rng.addEventListener("change", () => sync(rng.value, false));
        num.addEventListener("change", () => sync(num.value, false));
        row.append(lbl, rng, num);
        container.appendChild(row);
        sliderBindings.push({ key: sp.key, targetObj, rng, num });
      }
    }

    function rebuildControls() {
      sliderBindings = [];
      if (state.family === "karney") {
        ctrlTitle1El.textContent = "Ellipsoid & Common Start Q";
        ctrlTitle2El.textContent = "Geodesic Segments (Shortest Paths)";
        rangeWrapEl.hidden = true;
        buildSliders(geodCtrlEl, [
          { key: "ba",   label: "b/a ratio", min: 0.99, max: 2.6, step: 0.01, numStep: 0.001 },
          { key: "latQ", label: "lat_Q (\u00B0)", min: 0.0, max: 45.0, step: 0.5, numStep: 0.1 },
          { key: "frac", label: "cut frac", min: 0.85, max: 0.998, step: 0.001, numStep: 0.0005 },
        ], state.karney);
        buildSliders(rhumbCtrlEl, [
          { key: "azi1", label: "azi_1 (\u00B0)", min: 60, max: 165, step: 1, numStep: 0.1 },
          { key: "azi2", label: "azi_2 (\u00B0)", min: -165, max: -25, step: 1, numStep: 0.1 },
        ], state.karney);
      } else if (state.family === "cpa") {
        ctrlTitle1El.textContent = "Craft 1 (WGS84 Geodesic)";
        ctrlTitle2El.textContent = "Craft 2 (WGS84 Geodesic)";
        ctrlTitleRangeEl.textContent = "Flight Horizon & Clock";
        rangeWrapEl.hidden = false;
        buildSliders(geodCtrlEl, [
          { key: "lat1", label: "lat1 (\u00B0)", min: -85, max: 85, step: 0.5, numStep: 0.05 },
          { key: "lon1", label: "lon1 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.05 },
          { key: "azi1", label: "hdg1 (\u00B0)", min: 0, max: 359.5, step: 0.5, numStep: 0.1 },
          { key: "v1",   label: "v1 (m/s)", min: 20, max: 600, step: 5, numStep: 1 },
        ], state.cpa);
        buildSliders(rhumbCtrlEl, [
          { key: "lat2", label: "lat2 (\u00B0)", min: -85, max: 85, step: 0.5, numStep: 0.05 },
          { key: "lon2", label: "lon2 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.05 },
          { key: "azi2", label: "hdg2 (\u00B0)", min: 0, max: 359.5, step: 0.5, numStep: 0.1 },
          { key: "v2",   label: "v2 (m/s)", min: 20, max: 600, step: 5, numStep: 1 },
        ], state.cpa);
        buildSliders(rangeCtrlEl, [
          { key: "tMin",    label: "t (min)", min: 0, max: 720, step: 1, numStep: 0.5 },
          { key: "tMaxMin", label: "t_max (m)", min: 60, max: 720, step: 10, numStep: 5 },
        ], state.cpa);
      } else if (state.family === "los") {
        ctrlTitle1El.textContent = "Observer O\u2081 (3-D)";
        ctrlTitle2El.textContent = "Target T\u2082 (3-D)";
        rangeWrapEl.hidden = true;
        buildSliders(geodCtrlEl, [
          { key: "lat1", label: "lat1 (\u00B0)", min: -85, max: 85, step: 0.5, numStep: 0.05 },
          { key: "lon1", label: "lon1 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.05 },
          { key: "h1Km", label: "h1 (km)", min: 0, max: 2000, step: 5, numStep: 0.5 },
        ], state.los);
        buildSliders(rhumbCtrlEl, [
          { key: "lat2", label: "lat2 (\u00B0)", min: -85, max: 85, step: 0.5, numStep: 0.05 },
          { key: "lon2", label: "lon2 (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.05 },
          { key: "h2Km", label: "h2 (km)", min: 0, max: 1000, step: 2, numStep: 0.5 },
        ], state.los);
      } else if (state.mode === "segment") {
        ctrlTitle1El.textContent = state.family === "two_geod" ? "Geodesic 1 (Segment)" : "Geodesic (Orthodrome)";
        ctrlTitle2El.textContent = state.family === "two_geod" ? "Geodesic 2 (Segment)" : "Loxodrome (Rhumb Line)";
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
        const isTwo = state.family === "two_geod";
        ctrlTitle1El.textContent = isTwo ? "Geodesic 1" : "Geodesic (Orthodrome)";
        ctrlTitle2El.textContent = isTwo ? "Geodesic 2" : "Loxodrome (Rhumb Line)";
        ctrlTitleRangeEl.textContent = isTwo
          ? "Both-Geodesics Arc Window & Enumeration Limit"
          : "Geodesic Arc Window & Enumeration Limit";
        rangeWrapEl.hidden = state.mode !== "within";
        buildSliders(geodCtrlEl, [
          { key: "gla",  label: isTwo ? "lat1 (\u00B0)" : "lat_g (\u00B0)", min: -89.5, max: 89.5, step: 0.5, numStep: 0.01 },
          { key: "glo",  label: isTwo ? "lon1 (\u00B0)" : "lon_g (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
          { key: "gazi", label: isTwo ? "azi1 (\u00B0)" : "azi_g (\u00B0)", min: 0, max: 359.999, step: 0.5, numStep: 0.0001 },
        ], state.unb);
        buildSliders(rhumbCtrlEl, [
          { key: "rla",  label: isTwo ? "lat2 (\u00B0)" : "lat_r (\u00B0)", min: -89.5, max: 89.5, step: 0.1, numStep: 0.001 },
          { key: "rlo",  label: isTwo ? "lon2 (\u00B0)" : "lon_r (\u00B0)", min: -180, max: 180, step: 1, numStep: 0.01 },
          { key: "razi", label: isTwo ? "azi2 (\u00B0)" : "azi_r (\u00B0)", min: 0, max: 359.999, step: 0.1, numStep: 0.0001 },
        ], state.unb);
        if (state.mode === "within") {
          buildSliders(rangeCtrlEl, [
            { key: "sMinKm", label: "s_min (km)", min: -40000, max: 40000, step: 500, numStep: 10 },
            { key: "sMaxKm", label: "s_max (km)", min: 1000, max: 80000, step: 500, numStep: 10 },
            { key: "maxHits", label: "max hits", min: 1, max: 40, step: 1, numStep: 1 },
          ], state.range);
        }
      }
      syncHeroControl();
      updateStatusChrome();
    }

    function applyPreset(key, animateCamera) {
      stopPlay();
      const p = PRESETS[key] || PRESETS.trans_eq;
      state.presetKey = key;
      state.family = p.family || "geod_rhumb";
      state.mode = p.mode;
      state.ellKey = p.ellipsoid;
      state.seg = { ...p.seg };
      state.unb = { ...p.unb };
      state.range = { ...p.range };
      if (p.karney) state.karney = { ...p.karney };
      if (p.cpa) state.cpa = { ...p.cpa };
      if (p.los) state.los = { ...p.los };
      unbDirtySinceSeg = p.mode !== "segment";
      state.selectedHit = -1;
      clearHover(false);
      noteEl.textContent = p.note;
      noteEl.title = p.note;
      rebuildControls();
      if (animateCamera) {
        recomputeAndDraw(false);
        animateGlobeTo(p.view.lat, p.view.lon, p.view.zoom, 420);
        animateShapeTo(targetVisualC(state.ellKey), 340);
      } else {
        cancelGlobeAnim();
        cancelShapeAnim();
        state.view = { ...p.view, c: targetVisualC(state.ellKey) };
        recomputeAndDraw(false);
      }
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

    function sampleRhumbRange(a, f, lat, lon, azi, s0, s1, totalPts) {
      const ex = wasm.ex;
      const target = Math.max(2, Math.round(totalPts));
      if (target <= 960) {
        return samplePoints(ex.dromic_sample_rhumb, a, f, lat, lon, azi, s0, s1, target);
      }
      const chunks = Math.ceil((target - 1) / 960);
      const pts = [];
      for (let c = 0; c < chunks; c++) {
        const cs0 = s0 + ((s1 - s0) * c) / chunks;
        const cs1 = s0 + ((s1 - s0) * (c + 1)) / chunks;
        const cn = Math.max(2, Math.min(1024, Math.round((target - 1) / chunks) + 1));
        const seg = samplePoints(ex.dromic_sample_rhumb, a, f, lat, lon, azi, cs0, cs1, cn);
        for (let i = c === 0 ? 0 : 1; i < seg.length; i++) {
          pts.push(seg[i]);
        }
      }
      return pts;
    }

    function estimateRhumbWraps(latA, latB, aziDeg, ds, circ, f) {
      const aziRad = (aziDeg * Math.PI) / 180.0;
      if (Math.abs(Math.cos(aziRad)) > 1e-7 && Math.abs(latB - latA) > 1e-6) {
        const dPsi = Math.abs(isometricLat(latB, f) - isometricLat(latA, f));
        return (dPsi * Math.abs(Math.tan(aziRad))) / (2.0 * Math.PI);
      }
      const midLat = 0.5 * (latA + latB);
      const parCirc = circ * Math.max(0.05, Math.cos((midLat * Math.PI) / 180.0));
      return Math.abs(ds) / parCirc;
    }

    function buildUnboundedRhumb(a, f, u, hits, circ, mode, interactive) {
      if (!hits.length) {
        return {
          rhumbMain: sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, -1.2 * circ, 1.2 * circ, 460),
          rhumbExt: [],
          spiralCallout: "",
        };
      }

      let hMin = hits[0], hMax = hits[0], hNearest = hits[0];
      let maxWrapsFromR0 = 0;
      for (let i = 0; i < hits.length; i++) {
        const h = hits[i];
        if (h.sr < hMin.sr) hMin = h;
        if (h.sr > hMax.sr) hMax = h;
        if (Math.abs(h.sr) < Math.abs(hNearest.sr)) hNearest = h;
        const w0 = estimateRhumbWraps(u.rla, h.lat, u.razi, h.sr, circ, f);
        if (w0 > maxWrapsFromR0) maxWrapsFromR0 = w0;
      }

      const minHit = hMin.sr;
      const maxHit = hMax.sr;
      const spanMin = Math.min(0, minHit);
      const spanMax = Math.max(0, maxHit);
      const wrapsBetweenHits = estimateRhumbWraps(hMin.lat, hMax.lat, u.razi, maxHit - minHit, circ, f);
      const totalWraps = Math.max(maxWrapsFromR0, wrapsBetweenHits, (spanMax - spanMin) / circ);
      const MAX_CONTINUOUS_WRAPS = 24.0;
      const ptsPerWrap = interactive ? 48 : 72;
      const maxPts = interactive ? 2000 : 3200;
      const r0Circ = circ * Math.max(0.15, Math.cos((u.rla * Math.PI) / 180.0));

      if (totalWraps <= MAX_CONTINUOUS_WRAPS) {
        let rhumbMain = [];
        let rhumbExt = [];
        if (totalWraps > 2.5 && minHit >= 0) {
          const pts = Math.min(maxPts, Math.max(360, Math.ceil((totalWraps + 0.5) * ptsPerWrap)));
          rhumbMain = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, 0, maxHit + 0.30 * r0Circ, pts);
          rhumbExt = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, -0.35 * r0Circ, 0, 120);
        } else if (totalWraps > 2.5 && maxHit <= 0) {
          const pts = Math.min(maxPts, Math.max(360, Math.ceil((totalWraps + 0.5) * ptsPerWrap)));
          rhumbMain = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, minHit - 0.30 * r0Circ, 0, pts);
          rhumbExt = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, 0, 0.35 * r0Circ, 120);
        } else {
          const pad = Math.min(0.40 * circ, Math.max(0.20 * r0Circ, 0.15 * (spanMax - spanMin)));
          const pts = Math.min(maxPts, Math.max(460, Math.ceil((totalWraps + 0.8) * ptsPerWrap)));
          rhumbMain = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, spanMin - pad, spanMax + pad, pts);
        }
        const spiralCallout = totalWraps >= 4.0
          ? "~" + Math.round(totalWraps).toLocaleString("en-US") + " wraps (continuous)"
          : "";
        return { rhumbMain, rhumbExt, spiralCallout };
      }

      // Ultra-tight spiral (> 24 wraps): anchor R_0 with a dashed 2-wrap starter coil and draw
      // continuous or clustered solid coils across every crossing so neither R_0 nor any hit floats.
      const dir = hNearest.sr >= 0 ? 1 : -1;
      const rhumbExt = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, 0, dir * 2.0 * r0Circ, 280);
      const hitsWraps = Math.max(wrapsBetweenHits, (maxHit - minHit) / circ);
      let rhumbMain = [];
      if (hitsWraps <= MAX_CONTINUOUS_WRAPS) {
        const hitCirc = circ * Math.max(0.15, Math.cos((0.5 * (hMin.lat + hMax.lat) * Math.PI) / 180.0));
        const pts = Math.min(maxPts, Math.max(500, Math.ceil((hitsWraps + 2.5) * ptsPerWrap)));
        rhumbMain = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, minHit - 1.2 * hitCirc, maxHit + 1.0 * hitCirc, pts);
      } else {
        const rawIntervals = hits.map((h) => {
          const hCirc = circ * Math.max(0.15, Math.cos((h.lat * Math.PI) / 180.0));
          return [h.sr - 0.9 * hCirc, h.sr + 0.9 * hCirc];
        }).sort((p, q) => p[0] - q[0]);
        const merged = [rawIntervals[0]];
        for (let i = 1; i < rawIntervals.length; i++) {
          const prev = merged[merged.length - 1];
          if (rawIntervals[i][0] <= prev[1]) {
            prev[1] = Math.max(prev[1], rawIntervals[i][1]);
          } else {
            merged.push(rawIntervals[i]);
          }
        }
        const perSegBudget = Math.max(140, Math.min(520, Math.floor(maxPts / merged.length)));
        for (let i = 0; i < merged.length; i++) {
          if (i > 0) rhumbMain.push([NaN, NaN]);
          const seg = sampleRhumbRange(a, f, u.rla, u.rlo, u.razi, merged[i][0], merged[i][1], perSegBudget);
          for (let j = 0; j < seg.length; j++) rhumbMain.push(seg[j]);
        }
      }

      const wrapLbl = "~" + Math.round(totalWraps).toLocaleString("en-US") + " wraps";
      const spiralCallout = mode === "closest"
        ? wrapLbl + " \u00B7 O(1) Theorem 6"
        : wrapLbl + " \u00B7 middle loops omitted";
      return { rhumbMain, rhumbExt, spiralCallout };
    }

    function recompute(interactive) {
      if (!wasm) return null;
      const ell = ELLIPSOIDS[state.ellKey];
      const { a, f } = ell;
      const ex = wasm.ex;
      const scale = a / 6378137.0;
      const budgetMs = interactive ? 1.0 : 2.5;

      const hits = [];
      let geodMain = [];
      let geodExt = [];
      let rhumbMain = [];
      let rhumbExt = [];
      let endpoints = [];
      let phiMaxDeg = 90;
      let extraLbl = "Geod / Rhumb";
      let extraHtml = "\u2014";
      let spiralCallout = "";
      let solveUs = 0;

      if (state.family === "cpa") {
        const wa = ELLIPSOIDS.wgs84.a;
        const wf = ELLIPSOIDS.wgs84.f;
        const c = state.cpa;
        const tMaxS = Math.max(60.0, c.tMaxMin * 60.0);
        const tNowS = Math.max(0.0, Math.min(tMaxS, c.tMin * 60.0));
        const timed = ex.dromic_cpa_demo
          ? benchCall(() =>
              ex.dromic_cpa_demo(
                c.lat1, c.lon1, c.azi1, c.v1, c.lat2, c.lon2, c.azi2, c.v2, tMaxS, tNowS, 0
              ), budgetMs
            )
          : { res: 0, us: 0 };
        solveUs = timed.us;
        let cpaInfo = null;
        if (timed.res) {
          const out = wasm.readF64(13);
          const tCpa = out[0], distCpa = out[1];
          const la1Cpa = out[2], lo1Cpa = out[3], la2Cpa = out[4], lo2Cpa = out[5];
          const la1Now = out[6], lo1Now = out[7], la2Now = out[8], lo2Now = out[9];
          const distNow = out[10], dDot = out[11], g1AziNow = out[12];
          const nPts = interactive ? 140 : 220;
          geodMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, c.lat1, c.lon1, c.azi1, 0, c.v1 * tMaxS, nPts);
          rhumbMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, c.lat2, c.lon2, c.azi2, 0, c.v2 * tMaxS, nPts);

          let cpaNowChord = [];
          if (Number.isFinite(distNow) && distNow > 1.0 && Number.isFinite(g1AziNow)) {
            cpaNowChord = samplePoints(ex.dromic_sample_geodesic, wa, wf, la1Now, lo1Now, g1AziNow, 0, distNow, 48);
          }
          let cpaMinChord = [];
          if (Number.isFinite(distCpa) && distCpa > 1.0) {
            ex.dromic_geodesic_inverse(wa, wf, la1Cpa, lo1Cpa, la2Cpa, lo2Cpa);
            const invC = wasm.readF64(3);
            if (Number.isFinite(invC[0])) {
              cpaMinChord = samplePoints(ex.dromic_sample_geodesic, wa, wf, la1Cpa, lo1Cpa, invC[0], 0, distCpa, 48);
            }
          }

          hits.push({
            label: "C\u2081*",
            role: "Craft 1 at CPA",
            lat: la1Cpa, lon: lo1Cpa,
            sg: c.v1 * tCpa, sr: distCpa, gap: 0.0,
            isCpaRow: true, statusText: "CPA Lock (0.0 m/s)", alert: distCpa < 10000,
          });
          hits.push({
            label: "C\u2082*",
            role: "Craft 2 at CPA",
            lat: la2Cpa, lon: lo2Cpa,
            sg: c.v2 * tCpa, sr: distCpa, gap: 0.0,
            isCpaRow: true, statusText: "t = " + (tCpa / 60).toFixed(1) + " min", alert: distCpa < 10000,
          });
          const rateTxt = Math.abs(dDot) < 0.5
            ? "At CPA (0.0 m/s)"
            : (dDot < 0 ? "Closing " + (-dDot).toFixed(1) + " m/s" : "Opening +" + dDot.toFixed(1) + " m/s");
          hits.push({
            label: "t",
            role: "Live Craft 1 @ t",
            lat: la1Now, lon: lo1Now,
            sg: c.v1 * tNowS, sr: distNow, gap: 0.0,
            isCpaRow: true, isLiveRow: true, statusText: rateTxt, alert: false,
          });

          endpoints = [
            { id: "c1_start", tag: "C\u2081", kind: "geod", target: "cpa", latKey: "lat1", lonKey: "lon1", lat: c.lat1, lon: c.lon1, col: "#38bdf8" },
            { id: "c2_start", tag: "C\u2082", kind: "rhumb", target: "cpa", latKey: "lat2", lonKey: "lon2", lat: c.lat2, lon: c.lon2, col: "#f59e0b" },
            { id: "c1_now", tag: "P\u2081(t)", kind: "geod", locked: true, shape: "diamond", lat: la1Now, lon: lo1Now, col: "#38bdf8" },
            { id: "c2_now", tag: "P\u2082(t)", kind: "rhumb", locked: true, shape: "diamond", lat: la2Now, lon: lo2Now, col: "#f59e0b" },
          ];
          const atCpa = Math.abs(tNowS - tCpa) <= 90.0;
          extraLbl = "Live Sep @ t (" + (dDot < -0.5 ? "closing" : dDot > 0.5 ? "opening" : "CPA") + ")";
          extraHtml = '<span class="' + (atCpa ? "dex-c-ok" : "dex-c-geod") + '">' + fmtDistHtml(distNow) + "</span>";
          spiralCallout = atCpa
            ? "CPA Lock: " + fmtDist(distCpa) + " @ " + (tCpa / 60).toFixed(1) + " min"
            : rateTxt + " \u00B7 CPA in " + ((tCpa - tNowS) >= 0 ? "+" : "\u2212") + Math.abs((tCpa - tNowS) / 60).toFixed(1) + " min";
          cpaInfo = { tCpa, distCpa, tNowS, distNow, dDot, la1Now, lo1Now, la2Now, lo2Now, la1Cpa, lo1Cpa, la2Cpa, lo2Cpa, cpaNowChord, cpaMinChord };
        }
        phiMaxDeg = 90;
        return {
          ell: ELLIPSOIDS.wgs84, hits, geodMain, geodExt, rhumbMain, rhumbExt, endpoints,
          phiMaxDeg, extraLbl, extraHtml, spiralCallout, solveUs, cpaInfo,
        };
      }

      if (state.family === "los") {
        const L = state.los;
        const h1M = Math.max(0.0, L.h1Km * 1000.0);
        const h2M = Math.max(0.0, L.h2Km * 1000.0);
        const timed = ex.dromic_los_demo
          ? benchCall(() =>
              ex.dromic_los_demo(a, f, L.lat1, L.lon1, h1M, L.lat2, L.lon2, h2M),
              budgetMs
            )
          : { res: 0, us: 0 };
        solveUs = timed.us;
        let losInfo = null;
        if (timed.res) {
          const out = wasm.readF64(14);
          const visible = out[0] > 0.5;
          const clearance = out[1], slant = out[2], azi = out[3], elev = out[4];
          const ground = out[5], h1Slant = out[6], h1Ground = out[7], h1Dip = out[8];
          const h2Ground = out[9], gAzi1 = out[10], pLat = out[11], pLon = out[12], pSlant = out[13];

          if (Number.isFinite(ground) && ground > 1.0 && Number.isFinite(gAzi1)) {
            geodMain = samplePoints(ex.dromic_sample_geodesic, a, f, L.lat1, L.lon1, gAzi1, 0, ground, 180);
          }
          const ringSteps = interactive ? 64 : 96;
          if (h1M > 0.0 && ex.dromic_horizon_ring) {
            const cnt = ex.dromic_horizon_ring(a, f, L.lat1, L.lon1, h1M, ringSteps);
            if (cnt > 1) {
              const raw = wasm.readF64(cnt * 2);
              rhumbMain = new Array(cnt);
              for (let i = 0; i < cnt; i++) rhumbMain[i] = [raw[2 * i], raw[2 * i + 1]];
            }
          }
          if (h2M > 0.0 && ex.dromic_horizon_ring) {
            const cnt2 = ex.dromic_horizon_ring(a, f, L.lat2, L.lon2, h2M, 64);
            if (cnt2 > 1) {
              const raw2 = wasm.readF64(cnt2 * 2);
              rhumbExt = new Array(cnt2);
              for (let i = 0; i < cnt2; i++) rhumbExt[i] = [raw2[2 * i], raw2[2 * i + 1]];
            }
          }

          hits.push({
            label: visible ? "H" : "X",
            role: visible ? "Observer horizon tangent" : "Earth occlusion pierce point",
            lat: pLat, lon: pLon,
            sg: 0.0, sr: pSlant, gap: 0.0,
            isLosRow: true,
            col1Text: "0.0 m",
            col2Text: fmtDist(pSlant) + " slant",
            col3Text: visible ? "dip " + h1Dip.toFixed(2) + "\u00B0" : "Occluded!",
            alert: !visible,
          });
          hits.push({
            label: "O\u2081",
            role: "Observer (elevated)",
            lat: L.lat1, lon: L.lon1,
            sg: h1M, sr: h1Ground, gap: 0.0,
            isLosRow: true, isMetaRow: true,
            col1Text: fmtDist(h1M),
            col2Text: fmtDist(h1Ground) + " hor",
            col3Text: "az " + azi.toFixed(1) + "\u00B0 / el " + elev.toFixed(2) + "\u00B0",
            alert: false,
          });
          hits.push({
            label: "T\u2082",
            role: "Target (elevated)",
            lat: L.lat2, lon: L.lon2,
            sg: h2M, sr: slant, gap: 0.0,
            isLosRow: true, isMetaRow: true,
            col1Text: fmtDist(h2M),
            col2Text: fmtDist(slant) + " / " + fmtDist(ground),
            col3Text: visible ? "Visible \u2713" : "Blocked",
            alert: !visible,
          });

          endpoints = [
            { id: "o1", tag: "O\u2081", kind: "geod", target: "los", latKey: "lat1", lonKey: "lon1", lat: L.lat1, lon: L.lon1, col: "#38bdf8" },
            { id: "t2", tag: "T\u2082", kind: "rhumb", target: "los", latKey: "lat2", lonKey: "lon2", lat: L.lat2, lon: L.lon2, col: visible ? "#10b981" : "#f43f5e" },
          ];
          extraLbl = "Horizon Ground / Dip";
          extraHtml = '<span class="dex-c-rhumb">' + fmtKmNum(h1Ground) + '</span> <span class="dex-unit">km &middot; ' + h1Dip.toFixed(2) + "\u00B0</span>";
          spiralCallout = visible
            ? "Visible \u00B7 el " + elev.toFixed(2) + "\u00B0 > dip " + h1Dip.toFixed(2) + "\u00B0"
            : "Occluded by " + ell.short + " \u00B7 pierces @ " + fmtDist(pSlant);
          losInfo = {
            visible, clearance, slant, azi, elev, ground,
            h1Slant, h1Ground, h1Dip, h2Ground, pLat, pLon, pSlant,
            lat1: L.lat1, lon1: L.lon1, h1M, lat2: L.lat2, lon2: L.lon2, h2M, a, f,
          };
        }
        phiMaxDeg = 90;
        return {
          ell, hits, geodMain, geodExt, rhumbMain, rhumbExt, endpoints,
          phiMaxDeg, extraLbl, extraHtml, spiralCallout, solveUs, losInfo,
        };
      }

      if (state.family === "karney") {
        const k = state.karney;
        const fK = 1.0 - k.ba;
        const karneyEll = { name: "b/a = " + k.ba.toFixed(2), short: "b/a=" + k.ba.toFixed(2), a: 1.0, f: fK };
        const timed = benchCall(() =>
          ex.dromic_karney_demo(k.ba, k.latQ, k.lonQ, k.azi1, k.azi2, k.frac),
          interactive ? 0.6 : 1.5
        );
        const ok = timed.res;
        solveUs = timed.us;
        let karneyInfo = null;
        if (ok) {
          const out = wasm.readF64(23);
          const latR = out[0], lonR = out[1], d1 = out[2], d2 = out[3], gapDeg = out[4];
          const c1 = out[5], c2 = out[6], l1 = out[7], l2 = out[8];
          const costQ = out[9], costR = out[10];
          const e1Lat = out[11], e1Lon = out[12], e2Lat = out[13], e2Lon = out[14];
          const m1Lat = out[15], m1Lon = out[16], m2Lat = out[17], m2Lon = out[18];
          const dsigL1 = out[19], dsigL2 = out[20], uR = out[21], vR = out[22];
          const breaks = costR < costQ - 1e-9;
          const thmGap = (d1 + d2) - (c1 + c2);

          const sampleArb = (azi, ds0, ds1, n) => {
            const cnt = ex.dromic_sample_arbitrary_geodesic(fK, k.latQ, k.lonQ, azi, ds0, ds1, n);
            const raw = wasm.readF64(cnt * 2);
            const pts = new Array(cnt);
            for (let i = 0; i < cnt; i++) pts[i] = [raw[2 * i], raw[2 * i + 1]];
            return pts;
          };
          const nSeg = interactive ? 120 : 180;
          const nExt = interactive ? 140 : 220;
          geodMain = sampleArb(k.azi1, 0, dsigL1, nSeg);
          geodExt = sampleArb(k.azi1, -0.35, Math.max(dsigL1, uR) + 0.45, nExt);
          rhumbMain = sampleArb(k.azi2, 0, dsigL2, nSeg);
          rhumbExt = sampleArb(k.azi2, -0.35, Math.max(dsigL2, vR) + 0.45, nExt);

          hits.push({
            label: "Q",
            role: "Segment crossing",
            lat: k.latQ, lon: k.lonQ, sg: 0.0, sr: 0.0,
            costA: costQ, gap: 0.0, alert: false, isUnitA: true,
          });
          hits.push({
            label: "R",
            role: breaks ? "Closer off-segment crossing!" : "Off-segment crossing",
            lat: latR, lon: lonR, sg: d1, sr: d2,
            costA: costR, gap: gapDeg, alert: breaks, isUnitA: true,
          });
          endpoints = [
            { id: "m1", tag: "M\u2081", kind: "geod", locked: true, shape: "diamond", lat: m1Lat, lon: m1Lon, col: "#38bdf8" },
            { id: "e1", tag: "E\u2081", kind: "geod", locked: true, lat: e1Lat, lon: e1Lon, col: "#38bdf8" },
            { id: "m2", tag: "M\u2082", kind: "rhumb", locked: true, shape: "diamond", lat: m2Lat, lon: m2Lon, col: "#f59e0b" },
            { id: "e2", tag: "E\u2082", kind: "rhumb", locked: true, lat: e2Lat, lon: e2Lon, col: "#f59e0b" },
          ];
          extraLbl = "Axis Ratio b/a (Theorem 27)";
          extraHtml = k.ba <= 2.0 + 1e-9
            ? '<span class="dex-c-ok">' + k.ba.toFixed(2) + '</span> <span class="dex-unit">(&le; 2.0 Lean 4 \u2713)</span>'
            : '<span class="dex-c-err">' + k.ba.toFixed(2) + '</span> <span class="dex-unit">(&gt; 2.0 limit)</span>';
          spiralCallout = breaks
            ? "Counterexample: R (" + costR.toFixed(3) + "a) < Q (" + costQ.toFixed(3) + "a)"
            : (k.ba <= 2.0 + 1e-9 ? "Lean 4 proved: Q < R (b/a \u2264 2)" : "b/a > 2.0 \u00B7 Q < R here (sweep higher)");
          karneyInfo = { breaks, costQ, costR, c1, c2, l1, l2, thmGap, ba: k.ba, f: fK };
        }
        phiMaxDeg = 90;
        return {
          ell: karneyEll, hits, geodMain, geodExt, rhumbMain, rhumbExt, endpoints,
          phiMaxDeg, extraLbl, extraHtml, spiralCallout, solveUs, karneyInfo,
        };
      }

      if (state.family === "two_geod") {
        const wa = ELLIPSOIDS.wgs84.a;
        const wf = ELLIPSOIDS.wgs84.f;
        if (state.mode === "segment") {
          const s = state.seg;
          const timed = benchCall(() =>
            ex.dromic_geodesic_segment_intersect(
              s.gla1, s.glo1, s.gla2, s.glo2, s.rla1, s.rlo1, s.rla2, s.rlo2
            ), budgetMs
          );
          const found = timed.res;
          solveUs = timed.us;
          if (found) {
            const h = wasm.readF64(5);
            hits.push({ lat: h[0], lon: h[1], sg: h[2], sr: h[3], gap: h[4] });
          }
          ex.dromic_geodesic_inverse(wa, wf, s.gla1, s.glo1, s.gla2, s.glo2);
          const g1Inv = wasm.readF64(3);
          const g1Azi = g1Inv[0], g1Dist = g1Inv[2];
          ex.dromic_geodesic_inverse(wa, wf, s.rla1, s.rlo1, s.rla2, s.rlo2);
          const g2Inv = wasm.readF64(3);
          const g2Azi = g2Inv[0], g2Dist = g2Inv[2];

          phiMaxDeg = clairautMaxLatDeg(s.gla1, g1Azi, wf);
          const orbitPad = 14e6;
          if (Number.isFinite(g1Dist)) {
            geodMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, s.gla1, s.glo1, g1Azi, 0, g1Dist, 280);
            geodExt = samplePoints(ex.dromic_sample_geodesic, wa, wf, s.gla1, s.glo1, g1Azi, -orbitPad, g1Dist + orbitPad, 340);
          }
          if (Number.isFinite(g2Dist)) {
            rhumbMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, s.rla1, s.rlo1, g2Azi, 0, g2Dist, 280);
            rhumbExt = samplePoints(ex.dromic_sample_geodesic, wa, wf, s.rla1, s.rlo1, g2Azi, -orbitPad, g2Dist + orbitPad, 340);
          }
          endpoints = [
            { id: "g1", tag: "G\u2081\u2090", kind: "geod", target: "seg", latKey: "gla1", lonKey: "glo1", lat: s.gla1, lon: s.glo1, col: "#38bdf8" },
            { id: "g2", tag: "G\u2081\u2091", kind: "geod", target: "seg", latKey: "gla2", lonKey: "glo2", lat: s.gla2, lon: s.glo2, col: "#38bdf8" },
            { id: "r1", tag: "G\u2082\u2090", kind: "rhumb", target: "seg", latKey: "rla1", lonKey: "rlo1", lat: s.rla1, lon: s.rlo1, col: "#f59e0b" },
            { id: "r2", tag: "G\u2082\u2091", kind: "rhumb", target: "seg", latKey: "rla2", lonKey: "rlo2", lat: s.rla2, lon: s.rlo2, col: "#f59e0b" },
          ];
          extraLbl = "Geod 1 / Geod 2";
          if (Number.isFinite(g1Dist) && Number.isFinite(g2Dist)) {
            extraHtml = '<span class="dex-c-geod">' + fmtKmNum(g1Dist) + '</span> / <span class="dex-c-rhumb">' + fmtKmNum(g2Dist) + '</span> <span class="dex-unit">km</span>';
          }
        } else if (state.mode === "closest") {
          const u = state.unb;
          const timed = benchCall(() =>
            ex.dromic_geodesic_intersect(u.gla, u.glo, u.gazi, u.rla, u.rlo, u.razi),
            budgetMs
          );
          const found = timed.res;
          solveUs = timed.us;
          if (found) {
            const h = wasm.readF64(5);
            hits.push({ lat: h[0], lon: h[1], sg: h[2], sr: h[3], gap: h[4] });
          }
          phiMaxDeg = clairautMaxLatDeg(u.gla, u.gazi, wf);
          const halfOrbit = 20.5e6;
          const s1Mid = hits.length ? hits[0].sg : 0;
          const s2Mid = hits.length ? hits[0].sr : 0;
          geodMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, u.gla, u.glo, u.gazi, s1Mid - halfOrbit, s1Mid + halfOrbit, 440);
          rhumbMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, u.rla, u.rlo, u.razi, s2Mid - halfOrbit, s2Mid + halfOrbit, 440);
          endpoints = [
            { id: "g0", tag: "G\u2081", kind: "geod", target: "unb", latKey: "gla", lonKey: "glo", lat: u.gla, lon: u.glo, col: "#38bdf8" },
            { id: "r0", tag: "G\u2082", kind: "rhumb", target: "unb", latKey: "rla", lonKey: "rlo", lat: u.rla, lon: u.rlo, col: "#f59e0b" },
          ];
          extraLbl = 'Optimal <span class="dex-lbl-math">|s<sub>1</sub>| + |s<sub>2</sub>|</span>';
          extraHtml = hits.length ? fmtDistHtml(Math.abs(hits[0].sg) + Math.abs(hits[0].sr)) : "No crossing";
        } else {
          const u = state.unb;
          const r = state.range;
          const sMin = r.sMinKm * 1000.0;
          const sMax = Math.max(sMin + 1000.0, r.sMaxKm * 1000.0);
          const timed = benchCall(() =>
            ex.dromic_geodesic_intersections_within(
              u.gla, u.glo, u.gazi, u.rla, u.rlo, u.razi, sMin, sMax, sMin, sMax, 0.0, r.maxHits
            ), budgetMs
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
          phiMaxDeg = clairautMaxLatDeg(u.gla, u.gazi, wf);
          const gPts = Math.min(960, Math.max(460, Math.round(Math.abs(sMax - sMin) / 80000.0)));
          geodMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, u.gla, u.glo, u.gazi, sMin, sMax, gPts);
          rhumbMain = samplePoints(ex.dromic_sample_geodesic, wa, wf, u.rla, u.rlo, u.razi, sMin, sMax, gPts);
          endpoints = [
            { id: "g0", tag: "G\u2081", kind: "geod", target: "unb", latKey: "gla", lonKey: "glo", lat: u.gla, lon: u.glo, col: "#38bdf8" },
            { id: "r0", tag: "G\u2082", kind: "rhumb", target: "unb", latKey: "rla", lonKey: "rlo", lat: u.rla, lon: u.rlo, col: "#f59e0b" },
          ];
          extraLbl = "Arc Window";
          extraHtml = fmtKmNum(sMin) + ' \u2192 ' + fmtKmNum(sMax) + ' <span class="dex-unit">km</span>';
        }
        return {
          ell: ELLIPSOIDS.wgs84, hits, geodMain, geodExt, rhumbMain, rhumbExt, endpoints,
          phiMaxDeg, extraLbl, extraHtml, spiralCallout, solveUs,
        };
      }

      if (state.mode === "segment") {
        const s = state.seg;
        const timed = benchCall(() =>
          ex.dromic_geodesic_rhumb_segment_intersections(
            a, f, s.gla1, s.glo1, s.gla2, s.glo2, s.rla1, s.rlo1, s.rla2, s.rlo2
          ), budgetMs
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
          geodExt = samplePoints(ex.dromic_sample_geodesic, a, f, s.gla1, s.glo1, gAzi, -orbitPad, gDist + orbitPad, 340);
        }
        if (Number.isFinite(rDist)) {
          rhumbMain = samplePoints(ex.dromic_sample_rhumb, a, f, s.rla1, s.rlo1, rAzi, 0, rDist, 280);
          const rPad = Math.min(8e6 * scale, Math.max(2e6 * scale, rDist * 0.5));
          rhumbExt = samplePoints(ex.dromic_sample_rhumb, a, f, s.rla1, s.rlo1, rAzi, -rPad, rDist + rPad, 220);
        }
        endpoints = [
          { id: "g1", tag: "G\u2081", kind: "geod", target: "seg", latKey: "gla1", lonKey: "glo1", lat: s.gla1, lon: s.glo1, col: "#38bdf8" },
          { id: "g2", tag: "G\u2082", kind: "geod", target: "seg", latKey: "gla2", lonKey: "glo2", lat: s.gla2, lon: s.glo2, col: "#38bdf8" },
          { id: "r1", tag: "R\u2081", kind: "rhumb", target: "seg", latKey: "rla1", lonKey: "rlo1", lat: s.rla1, lon: s.rlo1, col: "#f59e0b" },
          { id: "r2", tag: "R\u2082", kind: "rhumb", target: "seg", latKey: "rla2", lonKey: "rlo2", lat: s.rla2, lon: s.rlo2, col: "#f59e0b" },
        ];
        const sharedEnds =
          Math.abs(s.gla1 - s.rla1) < 1e-4 && Math.abs(s.glo1 - s.rlo1) < 1e-4 &&
          Math.abs(s.gla2 - s.rla2) < 1e-4 && Math.abs(s.glo2 - s.rlo2) < 1e-4;
        if (sharedEnds && Number.isFinite(gDist) && Number.isFinite(rDist)) {
          extraLbl = "Great-Circle Savings";
          const diff = Math.max(0, rDist - gDist);
          const pct = rDist > 1e-6 ? (diff / rDist) * 100.0 : 0.0;
          extraHtml = '<span class="dex-c-ok">' + fmtDistHtml(diff) + '</span> <span class="dex-unit">(' + cleanZero(pct, 0.005).toFixed(2) + "%)</span>";
        } else if (Number.isFinite(gDist) && Number.isFinite(rDist)) {
          extraLbl = "Geod / Rhumb";
          if (Math.max(gDist, rDist) >= 1e3) {
            extraHtml = '<span class="dex-c-geod">' + fmtKmNum(gDist) + '</span> / <span class="dex-c-rhumb">' + fmtKmNum(rDist) + '</span> <span class="dex-unit">km</span>';
          } else {
            extraHtml = '<span class="dex-c-geod">' + cleanZero(gDist, 0.05).toFixed(1) + '</span> / <span class="dex-c-rhumb">' + cleanZero(rDist, 0.05).toFixed(1) + '</span> <span class="dex-unit">m</span>';
          }
        }
      } else if (state.mode === "closest") {
        const u = state.unb;
        const timed = benchCall(() =>
          ex.dromic_geodesic_rhumb_intersect(a, f, u.gla, u.glo, u.gazi, u.rla, u.rlo, u.razi),
          budgetMs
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
        const rBuilt = buildUnboundedRhumb(a, f, u, hits, circ, "closest", interactive);
        rhumbMain = rBuilt.rhumbMain;
        rhumbExt = rBuilt.rhumbExt;
        spiralCallout = rBuilt.spiralCallout;
        endpoints = [
          { id: "g0", tag: "G\u2080", kind: "geod", target: "unb", latKey: "gla", lonKey: "glo", lat: u.gla, lon: u.glo, col: "#38bdf8" },
          { id: "r0", tag: "R\u2080", kind: "rhumb", target: "unb", latKey: "rla", lonKey: "rlo", lat: u.rla, lon: u.rlo, col: "#f59e0b" },
        ];
        extraLbl = 'Optimal <span class="dex-lbl-math">|s<sub>g</sub>| + |s<sub>r</sub>|</span>';
        extraHtml = hits.length ? fmtDistHtml(Math.abs(hits[0].sg) + Math.abs(hits[0].sr)) : "No crossing";
      } else {
        const u = state.unb;
        const r = state.range;
        const sMin = r.sMinKm * 1000.0;
        const sMax = Math.max(sMin + 1000.0, r.sMaxKm * 1000.0);
        const timed = benchCall(() =>
          ex.dromic_geodesic_rhumb_intersections_within(
            a, f, u.gla, u.glo, u.gazi, u.rla, u.rlo, u.razi, sMin, sMax, r.maxHits
          ), budgetMs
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
        const gPts = Math.min(960, Math.max(460, Math.round(Math.abs(sMax - sMin) / (80000.0 * scale))));
        geodMain = samplePoints(ex.dromic_sample_geodesic, a, f, u.gla, u.glo, u.gazi, sMin, sMax, gPts);
        const circ = 2.0 * Math.PI * a;
        const rBuilt = buildUnboundedRhumb(a, f, u, hits, circ, "within", interactive);
        rhumbMain = rBuilt.rhumbMain;
        rhumbExt = rBuilt.rhumbExt;
        spiralCallout = rBuilt.spiralCallout;
        endpoints = [
          { id: "g0", tag: "G\u2080", kind: "geod", target: "unb", latKey: "gla", lonKey: "glo", lat: u.gla, lon: u.glo, col: "#38bdf8" },
          { id: "r0", tag: "R\u2080", kind: "rhumb", target: "unb", latKey: "rla", lonKey: "rlo", lat: u.rla, lon: u.rlo, col: "#f59e0b" },
        ];
        extraLbl = "Arc Window";
        extraHtml = fmtKmNum(sMin) + ' \u2192 ' + fmtKmNum(sMax) + ' <span class="dex-unit">km</span>';
      }

      return {
        ell, hits, geodMain, geodExt, rhumbMain, rhumbExt, endpoints,
        phiMaxDeg, extraLbl, extraHtml, spiralCallout, solveUs,
      };
    }

    function setupCanvas(canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const stage = canvas.parentElement;
      const cssW = Math.max(200, stage.clientWidth || 520);
      const cssH = Math.max(160, stage.clientHeight || Math.round(cssW * (386 / 520)));
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(targetW / cssW, 0, 0, targetH / cssH, 0, 0);
      return { ctx, w: cssW, h: cssH };
    }

    function projectGlobe(latDeg, lonDeg) {
      const lat0 = (state.view.lat * Math.PI) / 180.0;
      const lon0 = (state.view.lon * Math.PI) / 180.0;
      const sin0 = Math.sin(lat0), cos0 = Math.cos(lat0);
      const la = (latDeg * Math.PI) / 180.0;
      const dl = (lonDeg * Math.PI) / 180.0 - lon0;
      const sla = Math.sin(la), cla = Math.cos(la);
      const sdl = Math.sin(dl), cdl = Math.cos(dl);
      const c = globeGeom.c;
      const c2 = c * c;
      const invD = 1.0 / Math.sqrt(cla * cla + c2 * sla * sla);
      const cosBeta = cla * invD;
      const ySurf = c2 * sla * invD;
      return [
        globeGeom.cx + globeGeom.R * (cosBeta * sdl),
        globeGeom.cy - globeGeom.R * (cos0 * ySurf - sin0 * cosBeta * cdl),
        sin0 * sla + cos0 * cla * cdl,
      ];
    }

    function projectGlobeCam(latDeg, lonDeg, elevFrac) {
      const lat0 = (state.view.lat * Math.PI) / 180.0;
      const lon0 = (state.view.lon * Math.PI) / 180.0;
      const sin0 = Math.sin(lat0), cos0 = Math.cos(lat0);
      const la = (latDeg * Math.PI) / 180.0;
      const dl = (lonDeg * Math.PI) / 180.0 - lon0;
      const sla = Math.sin(la), cla = Math.cos(la);
      const sdl = Math.sin(dl), cdl = Math.cos(dl);
      const c = globeGeom.c;
      const c2 = c * c;
      const invD = 1.0 / Math.sqrt(cla * cla + c2 * sla * sla);
      const cosBeta = cla * invD;
      const ySurf = c2 * sla * invD;
      const h = elevFrac || 0.0;
      const px = cosBeta * sdl + h * (cla * sdl);
      const py = ySurf + h * sla;
      const pz = cosBeta * cdl + h * (cla * cdl);
      const sx = px;
      const sy = cos0 * py - sin0 * pz;
      const sz = sin0 * py + cos0 * pz;
      return [sx, sy, sz];
    }

    function unprojectGlobe(x, y) {
      const c = globeGeom.c;
      const K = globeGeom.K;
      const K2 = K * K;
      const sx = (x - globeGeom.cx) / globeGeom.R;
      const sy = (globeGeom.cy - y) / globeGeom.R;
      const inside = 1.0 - sx * sx - (sy * sy) / K2;
      if (inside < 0.0) return null;
      const lat0 = (state.view.lat * Math.PI) / 180.0;
      const lon0 = (state.view.lon * Math.PI) / 180.0;
      const sin0 = Math.sin(lat0), cos0 = Math.cos(lat0);
      const t = (-(1.0 - c * c) * sy * sin0 * cos0 + c * K * Math.sqrt(inside)) / K2;
      const px = sx;
      const py = sy * cos0 + t * sin0;
      const pz = -sy * sin0 + t * cos0;
      const lat = (Math.atan2(py / (c * c), Math.hypot(px, pz)) * 180.0) / Math.PI;
      const dLon = Math.atan2(px, pz);
      const lon = wrapLon(((lon0 + dLon) * 180.0) / Math.PI);
      return { lat: cleanZero(lat, 1e-9), lon };
    }

    function mercX(lon) {
      return mercGeom.pad.l + ((lon + 180.0) / 360.0) * mercGeom.pw;
    }

    function mercY(lat) {
      return mercGeom.pad.t + (0.5 - isometricLat(lat, mercGeom.f) / (2.0 * mercGeom.psiLim)) * mercGeom.ph;
    }

    function unprojectMerc(x, y, clampToPlot) {
      const { pad, pw, ph, psiLim, f } = mercGeom;
      if (!clampToPlot && (x < pad.l || x > pad.l + pw || y < pad.t || y > pad.t + ph)) {
        return null;
      }
      const cx = Math.max(pad.l, Math.min(pad.l + pw, x));
      const cy = Math.max(pad.t, Math.min(pad.t + ph, y));
      const lon = cleanZero(((cx - pad.l) / pw) * 360.0 - 180.0, 1e-9);
      const psi = (0.5 - (cy - pad.t) / ph) * (2.0 * psiLim);
      const lat = cleanZero(inverseIsometricLat(psi, f), 1e-9);
      return { lat, lon };
    }

    function drawHaloText(ctx, text, x, y, fill, align, haloWidth) {
      ctx.textAlign = align || "left";
      ctx.lineJoin = "round";
      ctx.lineWidth = haloWidth || 3.6;
      ctx.strokeStyle = "rgba(5, 11, 24, 0.94)";
      ctx.strokeText(text, x, y);
      ctx.fillStyle = fill;
      ctx.fillText(text, x, y);
    }

    function drawGlobe(res) {
      const { ctx, w, h } = setupCanvas(globeCanvas);

      // Subtle deep-space backdrop gradient
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.5, Math.min(w, h) * 0.08, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
      bg.addColorStop(0, "#0b172e");
      bg.addColorStop(1, "#050a16");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.5;
      const c = Number.isFinite(state.view.c) ? state.view.c : targetVisualC(state.ellKey);
      const c2 = c * c;
      const lat0R = (state.view.lat * Math.PI) / 180.0;
      const sLat0 = Math.sin(lat0R), cLat0 = Math.cos(lat0R);
      const K2 = sLat0 * sLat0 + c2 * cLat0 * cLat0;
      const K = Math.sqrt(K2);
      const RBase = Math.min(w, h) * 0.425;
      const fitR = Math.min(w * 0.425, (h * 0.44) / Math.max(1.0, K));
      const volScale = Math.abs(c - 1.0) < 1e-5 ? 1.0 : Math.pow(c, -1.0 / 3.0) * 0.975;
      const R = Math.min(RBase * volScale, fitR) * state.view.zoom;
      const Rx = R;
      const Ry = R * K;
      globeGeom = { cx, cy, R, Rx, Ry, c, K };

      const isMars = state.ellKey === "mars";
      globeAngleEl.textContent = fmtLatHemi(state.view.lat, 1) + ", " + fmtLonHemi(state.view.lon, 1);

      // Outer atmospheric corona (follows exact tilted-ellipsoid silhouette)
      ctx.save();
      ctx.translate(cx, cy);
      ctx.scale(1, K);
      const halo = ctx.createRadialGradient(0, 0, R * 0.90, 0, 0, R * 1.22);
      if (isMars) {
        halo.addColorStop(0, "rgba(234, 138, 92, 0.24)");
        halo.addColorStop(0.45, "rgba(180, 83, 46, 0.10)");
        halo.addColorStop(1, "rgba(5, 10, 22, 0)");
      } else {
        halo.addColorStop(0, "rgba(56, 189, 248, 0.24)");
        halo.addColorStop(0.45, "rgba(37, 99, 235, 0.09)");
        halo.addColorStop(1, "rgba(5, 10, 22, 0)");
      }
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(0, 0, R * 1.22, 0, Math.PI * 2);
      ctx.fill();

      // Rich 3D spheroid shading
      const sph = ctx.createRadialGradient(-R * 0.30, -R * 0.32, R * 0.06, 0, 0, R * 1.03);
      if (isMars) {
        sph.addColorStop(0, "#683524");
        sph.addColorStop(0.48, "#3a1b12");
        sph.addColorStop(0.86, "#1d0d09");
        sph.addColorStop(1, "#0d0605");
      } else {
        sph.addColorStop(0, "#1e3e6e");
        sph.addColorStop(0.48, "#0e2242");
        sph.addColorStop(0.86, "#071226");
        sph.addColorStop(1, "#040a16");
      }
      ctx.fillStyle = sph;
      ctx.beginPath();
      ctx.arc(0, 0, R, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.ellipse(cx, cy, Rx, Ry, 0, 0, Math.PI * 2);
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
          const lat = pts[i][0], lon = pts[i][1];
          if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
            open = false;
            continue;
          }
          const [x, y, z] = projectGlobe(lat, lon);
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

      // Graticule
      const gratEq = isMars ? "rgba(222, 148, 114, 0.58)" : "rgba(118, 170, 232, 0.70)";
      const gratPm = isMars ? "rgba(196, 126, 94, 0.48)" : "rgba(96, 145, 206, 0.56)";
      const gratLat = isMars ? "rgba(148, 86, 62, 0.36)" : "rgba(52, 88, 138, 0.40)";
      const gratLon = isMars ? "rgba(148, 86, 62, 0.32)" : "rgba(52, 88, 138, 0.36)";
      for (let lat = -75; lat <= 75; lat += 15) {
        const pts = [];
        for (let lon = -180; lon <= 180; lon += 4) pts.push([lat, lon]);
        if (lat === 0) {
          drawPolyline(pts, true, gratEq, 1.2, [5, 4]);
        } else {
          drawPolyline(pts, true, gratLat, 0.75);
        }
      }
      for (let lon = -180; lon < 180; lon += 15) {
        const pts = [];
        for (let lat = -88; lat <= 88; lat += 3) pts.push([lat, lon]);
        drawPolyline(pts, true, lon === 0 ? gratPm : gratLon, lon === 0 ? 0.95 : 0.75);
      }

      // Natural Earth 110m shaded landmasses + exact horizon-clipped coastlines on Earth-like ellipsoids
      if (earthLand && state.showLand && isEarthLike()) {
        const lon0R = (state.view.lon * Math.PI) / 180.0;
        const sLon0 = Math.sin(lon0R), cLon0 = Math.cos(lon0R);
        const TAU = Math.PI * 2.0;
        const oneMinusC2 = 1.0 - c2;

        // Pre-rotate unit normals (nE, nU, nV) and exact ellipsoid surface projections (sx, sy)
        const rotRings = [];
        for (let r = 0; r < earthLand.length; r++) {
          const ring = earthLand[r];
          const n = ring.gCount;
          if (n < 3) continue;
          const xyz = ring.globeXyz;
          const sxArr = new Float32Array(n);
          const syArr = new Float32Array(n);
          const nEArr = new Float32Array(n);
          const nUArr = new Float32Array(n);
          const rzArr = new Float32Array(n);
          let frontCnt = 0;
          let firstBack = -1;
          for (let i = 0; i < n; i++) {
            const ux = xyz[3 * i], uy = xyz[3 * i + 1], uz = xyz[3 * i + 2];
            const nE = ux * cLon0 - uz * sLon0;
            const rz0 = ux * sLon0 + uz * cLon0;
            const nU = uy * cLat0 - rz0 * sLat0;
            let nV = uy * sLat0 + rz0 * cLat0;
            if (nV === 0) nV = 1e-12;
            const invD = 1.0 / Math.sqrt(Math.max(1e-12, 1.0 - oneMinusC2 * uy * uy));
            sxArr[i] = nE * invD;
            syArr[i] = (c2 * uy * cLat0 - rz0 * sLat0) * invD;
            nEArr[i] = nE;
            nUArr[i] = nU;
            rzArr[i] = nV;
            if (nV > 0) frontCnt++;
            else if (firstBack < 0) firstBack = i;
          }
          rotRings.push({ n, sxArr, syArr, nEArr, nUArr, rzArr, frontCnt, firstBack });
        }

        // Exact horizon point on the tilted ellipsoid silhouette from interpolated camera normal
        const horizonEllPoint = (nE1, nU1, nE2, nU2, t) => {
          const hE = nE1 + t * (nE2 - nE1);
          const hU = nU1 + t * (nU2 - nU1);
          const invN = 1.0 / (Math.hypot(hE, hU) || 1.0);
          const cosT = hE * invN;
          const sinT = hU * invN;
          const invDh = 1.0 / Math.sqrt(cosT * cosT + K2 * sinT * sinT);
          const hx = cosT * invDh;
          const hy = (K2 * sinT) * invDh;
          const ang = Math.atan2(-K * sinT, cosT);
          return [cx + Rx * hx, cy - Rx * hy, ang];
        };

        // Pass 1: Faint ghosted back-hemisphere coastlines for 3D depth
        ctx.beginPath();
        for (let r = 0; r < rotRings.length; r++) {
          const { n, sxArr, syArr, rzArr, frontCnt } = rotRings[r];
          if (frontCnt === n) continue;
          for (let i = 0; i < n; i++) {
            const j = (i + 1) % n;
            if (rzArr[i] < 0 && rzArr[j] < 0) {
              ctx.moveTo(cx + Rx * sxArr[i], cy - Rx * syArr[i]);
              ctx.lineTo(cx + Rx * sxArr[j], cy - Rx * syArr[j]);
            }
          }
        }
        ctx.strokeStyle = "rgba(96, 152, 218, 0.09)";
        ctx.lineWidth = 0.7;
        ctx.stroke();

        // Pass 2: Exact nV=0 horizon-clipped translucent landmass fill (all 127 rings CW on canvas)
        ctx.beginPath();
        for (let r = 0; r < rotRings.length; r++) {
          const { n, sxArr, syArr, nEArr, nUArr, rzArr, frontCnt, firstBack } = rotRings[r];
          if (frontCnt === 0) continue;
          if (frontCnt === n) {
            ctx.moveTo(cx + Rx * sxArr[0], cy - Rx * syArr[0]);
            for (let i = 1; i < n; i++) {
              ctx.lineTo(cx + Rx * sxArr[i], cy - Rx * syArr[i]);
            }
            ctx.closePath();
            continue;
          }
          const chains = [];
          let curPts = null;
          let entryAngle = 0;
          for (let step = 0; step < n; step++) {
            const i = (firstBack + step) % n;
            const j = (i + 1) % n;
            const z1 = rzArr[i], z2 = rzArr[j];
            if (z1 < 0 && z2 > 0) {
              const t = z1 / (z1 - z2);
              const [ex, ey, ang] = horizonEllPoint(nEArr[i], nUArr[i], nEArr[j], nUArr[j], t);
              entryAngle = ang;
              curPts = [[ex, ey], [cx + Rx * sxArr[j], cy - Rx * syArr[j]]];
            } else if (z1 > 0 && z2 > 0) {
              if (curPts) curPts.push([cx + Rx * sxArr[j], cy - Rx * syArr[j]]);
            } else if (z1 > 0 && z2 < 0) {
              const t = z1 / (z1 - z2);
              const [ex, ey, ang] = horizonEllPoint(nEArr[i], nUArr[i], nEArr[j], nUArr[j], t);
              if (curPts) {
                curPts.push([ex, ey]);
                chains.push({ entryAngle, exitAngle: ang, pts: curPts, visited: false });
                curPts = null;
              }
            }
          }
          // Reconnect chains along the exact elliptical horizon clockwise (interior land is on the right)
          for (let cIdx = 0; cIdx < chains.length; cIdx++) {
            if (chains[cIdx].visited) continue;
            let cur = chains[cIdx];
            let first = true;
            while (cur && !cur.visited) {
              cur.visited = true;
              const pts = cur.pts;
              if (first) {
                ctx.moveTo(pts[0][0], pts[0][1]);
                first = false;
              } else {
                ctx.lineTo(pts[0][0], pts[0][1]);
              }
              for (let k = 1; k < pts.length; k++) {
                ctx.lineTo(pts[k][0], pts[k][1]);
              }
              let best = null;
              let bestDelta = Infinity;
              for (let m = 0; m < chains.length; m++) {
                const cand = chains[m];
                let d = (cand.entryAngle - cur.exitAngle) % TAU;
                if (d < 0) d += TAU;
                if (d < bestDelta) {
                  bestDelta = d;
                  best = cand;
                }
              }
              if (!best) break;
              ctx.ellipse(cx, cy, Rx, Ry, 0, cur.exitAngle, best.entryAngle, false);
              cur = best === chains[cIdx] ? null : best;
            }
            ctx.closePath();
          }
        }
        ctx.fillStyle = "rgba(38, 78, 134, 0.36)";
        ctx.fill();

        // Pass 3: Crisp horizon-clipped front-hemisphere coastlines (soft halo + hairline)
        ctx.beginPath();
        for (let r = 0; r < rotRings.length; r++) {
          const { n, sxArr, syArr, nEArr, nUArr, rzArr, frontCnt } = rotRings[r];
          if (frontCnt === 0) continue;
          for (let i = 0; i < n; i++) {
            const j = (i + 1) % n;
            const z1 = rzArr[i], z2 = rzArr[j];
            if (z1 > 0 && z2 > 0) {
              ctx.moveTo(cx + Rx * sxArr[i], cy - Rx * syArr[i]);
              ctx.lineTo(cx + Rx * sxArr[j], cy - Rx * syArr[j]);
            } else if ((z1 > 0) !== (z2 > 0)) {
              const t = z1 / (z1 - z2);
              const [ex, ey] = horizonEllPoint(nEArr[i], nUArr[i], nEArr[j], nUArr[j], t);
              if (z1 > 0) {
                ctx.moveTo(cx + Rx * sxArr[i], cy - Rx * syArr[i]);
                ctx.lineTo(ex, ey);
              } else {
                ctx.moveTo(ex, ey);
                ctx.lineTo(cx + Rx * sxArr[j], cy - Rx * syArr[j]);
              }
            }
          }
        }
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.strokeStyle = "rgba(56, 132, 216, 0.14)";
        ctx.lineWidth = 2.6;
        ctx.stroke();
        ctx.strokeStyle = "rgba(134, 188, 244, 0.56)";
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }

      // Subtle crisp degree labels on visible front hemisphere (z > 0.35), skipping markers within 26px
      const globeObstacles = [];
      if (res) {
        for (const h of res.hits) {
          const [ox, oy, oz] = projectGlobe(h.lat, h.lon);
          if (oz >= -0.02) globeObstacles.push([ox, oy]);
        }
        for (const ep of res.endpoints) {
          const [ox, oy, oz] = projectGlobe(ep.lat, ep.lon);
          if (oz >= -0.02) globeObstacles.push([ox, oy]);
        }
      }
      const isClearOfObstacles = (x, y) => {
        for (let i = 0; i < globeObstacles.length; i++) {
          if (Math.hypot(x - globeObstacles[i][0], y - globeObstacles[i][1]) < 26) return false;
        }
        return true;
      };
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (const lon of [-120, -60, 0, 60, 120, 180]) {
        const [gx, gy, gz] = projectGlobe(0, lon);
        if (gz > 0.35 && isClearOfObstacles(gx, gy + 6)) {
          const txt = lon === 0 ? "0\u00B0" : lon === 180 ? "180\u00B0" : Math.abs(lon) + "\u00B0" + (lon > 0 ? "E" : "W");
          drawHaloText(ctx, txt, gx, gy + 11, "rgba(148, 179, 218, 0.62)", "center", 3.0);
        }
      }
      for (const lat of [-60, -30, 30, 60]) {
        const [gx, gy, gz] = projectGlobe(lat, 0);
        if (gz > 0.35 && isClearOfObstacles(gx + 10, gy)) {
          const txt = Math.abs(lat) + "\u00B0" + (lat > 0 ? "N" : "S");
          drawHaloText(ctx, txt, gx + 5, gy + 3, "rgba(148, 179, 218, 0.58)", "left", 3.0);
        }
      }

      if (res) {
        // Back-hemisphere dashed curves
        drawPolyline(res.geodExt, false, "rgba(56, 189, 248, 0.11)", 1.2, [4, 5]);
        drawPolyline(res.rhumbExt, false, "rgba(245, 158, 11, 0.11)", 1.2, [4, 5]);
        drawPolyline(res.geodMain, false, "rgba(56, 189, 248, 0.20)", 1.7, [4, 5]);
        drawPolyline(res.rhumbMain, false, "rgba(245, 158, 11, 0.20)", 1.7, [4, 5]);

        // Front-hemisphere dashed continuations
        drawPolyline(res.geodExt, true, "rgba(56, 189, 248, 0.26)", 1.4, [6, 5]);
        drawPolyline(res.rhumbExt, true, "rgba(245, 158, 11, 0.26)", 1.4, [6, 5]);

        // Front-hemisphere luminous curves (outer glow + core + subtle bright center)
        drawPolyline(res.geodMain, true, "rgba(56, 189, 248, 0.26)", 7.5);
        drawPolyline(res.geodMain, true, "#38bdf8", 2.7);
        drawPolyline(res.geodMain, true, "rgba(224, 242, 254, 0.50)", 0.9);

        drawPolyline(res.rhumbMain, true, "rgba(245, 158, 11, 0.26)", 7.5);
        drawPolyline(res.rhumbMain, true, "#f59e0b", 2.7);
        drawPolyline(res.rhumbMain, true, "rgba(254, 243, 199, 0.48)", 0.9);

        if (res.cpaInfo) {
          drawPolyline(res.cpaInfo.cpaMinChord, false, "rgba(16, 185, 129, 0.30)", 1.5, [4, 4]);
          drawPolyline(res.cpaInfo.cpaMinChord, true, "rgba(16, 185, 129, 0.38)", 5.5);
          drawPolyline(res.cpaInfo.cpaMinChord, true, "#10b981", 2.1, [5, 4]);
          drawPolyline(res.cpaInfo.cpaNowChord, false, "rgba(226, 232, 240, 0.22)", 1.2, [3, 4]);
          drawPolyline(res.cpaInfo.cpaNowChord, true, "rgba(226, 232, 240, 0.85)", 1.7, [3, 4]);
        }
      }

      // Pole labels only when clearly inside the sphere (avoid rim clip)
      ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (const [pLat, txt] of [[90, "N"], [-90, "S"]]) {
        const [px, py, pz] = projectGlobe(pLat, 0);
        if (pz > 0.22 && isClearOfObstacles(px, py)) {
          drawHaloText(ctx, txt, px, py + 3.5, "rgba(186, 210, 242, 0.88)", "center", 3.2);
        }
      }

      if (res) {
        // Endpoints
        for (const ep of res.endpoints) {
          const [px, py, pz] = projectGlobe(ep.lat, ep.lon);
          const isHov = hover.active && hover.epId === ep.id;
          if (pz >= -0.02) {
            if (isHov) {
              ctx.fillStyle = ep.kind === "geod" ? "rgba(56, 189, 248, 0.30)" : "rgba(245, 158, 11, 0.30)";
              ctx.beginPath();
              ctx.arc(px, py, 10, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.fillStyle = ep.col;
            ctx.strokeStyle = "#f8fafc";
            ctx.lineWidth = isHov ? 2.0 : 1.3;
            const rEp = isHov ? 5.2 : 4.0;
            ctx.beginPath();
            if (ep.shape === "diamond") {
              ctx.moveTo(px, py - rEp - 1.2);
              ctx.lineTo(px + rEp + 1.2, py);
              ctx.lineTo(px, py + rEp + 1.2);
              ctx.lineTo(px - rEp - 1.2, py);
              ctx.closePath();
            } else {
              ctx.arc(px, py, rEp, 0, Math.PI * 2);
            }
            ctx.fill();
            ctx.stroke();
            if (ep.locked && ep.tag) {
              ctx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
              drawHaloText(ctx, ep.tag, px + 6.5, py - 4.5, "#e2e8f0", "left", 3.4);
            }
          }
        }

        // Intersections
        res.hits.forEach((hit, idx) => {
          if (hit.isLiveRow || hit.isMetaRow) return;
          const [px, py, pz] = projectGlobe(hit.lat, hit.lon);
          const sel = idx === state.selectedHit;
          const isHov = hover.active && hover.hitIdx === idx;
          const isAlert = Boolean(hit.alert);
          const hitStroke = isAlert ? "#f43f5e" : "#10b981";
          const hitHaloHi = isAlert ? "rgba(251, 113, 133, 0.44)" : "rgba(52, 211, 153, 0.38)";
          const hitHaloLo = isAlert ? "rgba(251, 113, 133, 0.28)" : "rgba(52, 211, 153, 0.20)";
          const hitRing = isAlert ? "rgba(253, 164, 175, 0.85)" : "rgba(110, 231, 183, 0.80)";
          const hitBackHi = isAlert ? "rgba(251, 113, 133, 0.78)" : "rgba(52, 211, 153, 0.72)";
          const hitBackLo = isAlert ? "rgba(244, 63, 94, 0.42)" : "rgba(16, 185, 129, 0.32)";
          const lbl = hit.label || String(idx + 1);
          if (pz >= -0.02) {
            const haloR = (sel || isHov || isAlert) ? 15.5 : 10.5;
            ctx.fillStyle = (sel || isHov) ? hitHaloHi : hitHaloLo;
            ctx.beginPath();
            ctx.arc(px, py, haloR, 0, Math.PI * 2);
            ctx.fill();

            if (sel || isHov || isAlert) {
              ctx.strokeStyle = hitRing;
              ctx.lineWidth = 1.25;
              ctx.beginPath();
              ctx.arc(px, py, 9.5, 0, Math.PI * 2);
              ctx.stroke();
            }

            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = hitStroke;
            ctx.lineWidth = (sel || isHov || isAlert) ? 2.6 : 2.0;
            ctx.beginPath();
            ctx.arc(px, py, (sel || isHov || isAlert) ? 5.4 : 4.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
            drawHaloText(ctx, lbl, px + 8, py - 6.5, isAlert ? "#fecdd3" : "#f8fafc", "left", 4.0);
          } else {
            ctx.strokeStyle = (sel || isHov) ? hitBackHi : hitBackLo;
            ctx.lineWidth = (sel || isHov) ? 1.8 : 1.25;
            ctx.setLineDash([2.5, 2.5]);
            ctx.beginPath();
            ctx.arc(px, py, (sel || isHov) ? 6.5 : 4.5, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        });
      }

      // Synced live hover target reticle on Globe
      if (hover.active && hover.hitIdx < 0) {
        const [hx, hy, hz] = projectGlobe(hover.lat, hover.lon);
        if (hz >= -0.015) {
          ctx.strokeStyle = "rgba(226, 232, 240, 0.82)";
          ctx.lineWidth = 1.15;
          ctx.beginPath();
          ctx.arc(hx, hy, 6.5, 0, Math.PI * 2);
          ctx.moveTo(hx - 11, hy); ctx.lineTo(hx - 4, hy);
          ctx.moveTo(hx + 4, hy); ctx.lineTo(hx + 11, hy);
          ctx.moveTo(hx, hy - 11); ctx.lineTo(hx, hy - 4);
          ctx.moveTo(hx, hy + 4); ctx.lineTo(hx, hy + 11);
          ctx.stroke();
        } else {
          ctx.strokeStyle = "rgba(226, 232, 240, 0.36)";
          ctx.lineWidth = 1.1;
          ctx.setLineDash([2.5, 2.5]);
          ctx.beginPath();
          ctx.arc(hx, hy, 6.0, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      // Subtle inner Fresnel atmospheric rim lighting (matches tilted-ellipsoid silhouette)
      ctx.save();
      ctx.translate(cx, cy);
      ctx.scale(1, K);
      const fresnel = ctx.createRadialGradient(0, 0, R * 0.82, 0, 0, R);
      if (isMars) {
        fresnel.addColorStop(0, "rgba(234, 138, 92, 0)");
        fresnel.addColorStop(0.75, "rgba(234, 138, 92, 0.06)");
        fresnel.addColorStop(1, "rgba(251, 176, 134, 0.24)");
      } else {
        fresnel.addColorStop(0, "rgba(56, 189, 248, 0)");
        fresnel.addColorStop(0.75, "rgba(56, 189, 248, 0.05)");
        fresnel.addColorStop(1, "rgba(125, 211, 252, 0.24)");
      }
      ctx.fillStyle = fresnel;
      ctx.beginPath();
      ctx.arc(0, 0, R, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.restore();

      // Crisp uniform-width outer ellipsoid rim
      ctx.strokeStyle = isMars ? "rgba(244, 162, 118, 0.52)" : "rgba(96, 165, 250, 0.52)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.ellipse(cx, cy, Rx, Ry, 0, 0, Math.PI * 2);
      ctx.stroke();

      // Elevated 3-D Line-of-Sight chord & altitude masts (drawn outside limb clip at true 1:1 h/a scale)
      if (res && res.losInfo) {
        const L = res.losInfo;
        const e1 = Math.min(0.45, Math.max(0, L.h1M / L.a));
        const e2 = Math.min(0.45, Math.max(0, L.h2M / L.a));
        const p1Base = projectGlobeCam(L.lat1, L.lon1, 0);
        const p1Top = projectGlobeCam(L.lat1, L.lon1, e1);
        const p2Base = projectGlobeCam(L.lat2, L.lon2, 0);
        const p2Top = projectGlobeCam(L.lat2, L.lon2, e2);

        const isPointVisible = (sx, sy, sz) => {
          const inside = 1.0 - sx * sx - (sy * sy) / K2;
          if (inside <= 0.0) return true;
          const tFront = (-(1.0 - c2) * sy * sLat0 * cLat0 + c * K * Math.sqrt(inside)) / K2;
          return sz >= tFront - 1e-4;
        };

        const toScr = (p) => [cx + R * p[0], cy - R * p[1]];

        // Subtle radial altitude masts from surface to elevated nodes
        const drawMast = (pB, pT, col) => {
          const [bx, by] = toScr(pB);
          const [tx, ty] = toScr(pT);
          if (Math.hypot(tx - bx, ty - by) < 1.5) return;
          const vis = isPointVisible(pT[0], pT[1], pT[2]);
          ctx.save();
          ctx.strokeStyle = vis ? col : "rgba(148, 163, 184, 0.30)";
          ctx.lineWidth = vis ? 1.5 : 1.0;
          ctx.setLineDash([2.5, 2.5]);
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(tx, ty);
          ctx.stroke();
          ctx.restore();
        };
        drawMast(p1Base, p1Top, "rgba(125, 211, 252, 0.85)");
        drawMast(p2Base, p2Top, L.visible ? "rgba(110, 231, 183, 0.85)" : "rgba(251, 113, 133, 0.85)");

        // Straight 3-D chord sampled along u in [0, 1] with exact ellipsoid depth occlusion
        const steps = 64;
        const chordPts = new Array(steps + 1);
        for (let i = 0; i <= steps; i++) {
          const u = i / steps;
          const sx = p1Top[0] + u * (p2Top[0] - p1Top[0]);
          const sy = p1Top[1] + u * (p2Top[1] - p1Top[1]);
          const sz = p1Top[2] + u * (p2Top[2] - p1Top[2]);
          chordPts[i] = [cx + R * sx, cy - R * sy, isPointVisible(sx, sy, sz)];
        }
        const strokeChordPass = (wantVis, style, width, dash) => {
          ctx.save();
          ctx.strokeStyle = style;
          ctx.lineWidth = width;
          ctx.lineCap = "round";
          ctx.setLineDash(dash || []);
          ctx.beginPath();
          let open = false;
          for (let i = 0; i <= steps; i++) {
            const [px, py, vis] = chordPts[i];
            if (vis === wantVis) {
              if (!open) { ctx.moveTo(px, py); open = true; }
              else { ctx.lineTo(px, py); }
            } else {
              open = false;
            }
          }
          ctx.stroke();
          ctx.restore();
        };
        const mainCol = L.visible ? "#10b981" : "#f43f5e";
        const glowCol = L.visible ? "rgba(16, 185, 129, 0.36)" : "rgba(244, 63, 94, 0.34)";
        strokeChordPass(false, L.visible ? "rgba(16, 185, 129, 0.32)" : "rgba(244, 63, 94, 0.38)", 1.5, [4, 4]);
        strokeChordPass(true, glowCol, 6.5, []);
        strokeChordPass(true, mainCol, 2.3, L.visible ? [] : [7, 4]);

        // Elevated node markers (Observer O1 & Target T2)
        const drawElevNode = (pT, fill, tag) => {
          const [tx, ty] = toScr(pT);
          const vis = isPointVisible(pT[0], pT[1], pT[2]);
          ctx.save();
          ctx.globalAlpha = vis ? 1.0 : 0.45;
          ctx.fillStyle = fill;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(tx, ty, 5.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
          drawHaloText(ctx, tag, tx + 8, ty - 5, "#f8fafc", "left", 3.6);
          ctx.restore();
        };
        drawElevNode(p1Top, "#38bdf8", "O\u2081 (" + Math.round(L.h1M / 1000) + " km)");
        drawElevNode(p2Top, L.visible ? "#10b981" : "#f43f5e", "T\u2082 (" + Math.round(L.h2M / 1000) + " km)");
      }

      const activeEll = ELLIPSOIDS[state.ellKey];
      if (state.family === "karney") {
        const ba = state.karney.ba;
        const fK = 1.0 - ba;
        shapeBadgeEl.textContent = "b/a = " + ba.toFixed(2) + " (f = " + (fK < 0 ? "\u2212" : "") + Math.abs(fK).toFixed(2) + ") \u00B7 true 1\u00D7 shape";
        shapeBadgeEl.title = "Rendered at true 1:1 ellipsoidal aspect ratio b/a = 1 \u2212 f.";
        shapeBadgeEl.hidden = false;
      } else if (state.family === "los") {
        shapeBadgeEl.textContent = activeEll.short + " \u00B7 true 1\u00D7 3D scale";
        shapeBadgeEl.title = "Globe and elevated altitudes h\u2081, h\u2082 are rendered at true 1:1 geometric scale h / a.";
        shapeBadgeEl.hidden = false;
      } else if (activeEll && Math.abs(activeEll.f) > 1e-12) {
        shapeBadgeEl.textContent = activeEll.short + " \u00B7 " + VISUAL_FLATTEN_EXAG + "\u00D7 visual f";
        shapeBadgeEl.title = "3D globe polar flattening is visually exaggerated " + VISUAL_FLATTEN_EXAG + "\u00D7 for clarity; all solver math uses the exact ellipsoid f.";
        shapeBadgeEl.hidden = false;
      } else {
        shapeBadgeEl.hidden = true;
      }

      if (res && res.spiralCallout) {
        spiralBadgeEl.textContent = res.spiralCallout;
        spiralBadgeEl.hidden = false;
      } else {
        spiralBadgeEl.hidden = true;
      }
    }

    function drawMercator(res) {
      const { ctx, w, h } = setupCanvas(mercCanvas);
      ctx.fillStyle = "#060c19";
      ctx.fillRect(0, 0, w, h);

      const pad = { l: 42, r: 14, t: 16, b: 26 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      const f = res ? res.ell.f : ELLIPSOIDS[state.ellKey].f;
      const psiLim = isometricLat(82.0, f);
      mercGeom = { w, h, pad, pw, ph, psiLim, f };

      // Plot well background
      const wellGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
      wellGrad.addColorStop(0, "#091326");
      wellGrad.addColorStop(0.5, "#0b1830");
      wellGrad.addColorStop(1, "#091326");
      ctx.fillStyle = wellGrad;
      ctx.fillRect(pad.l, pad.t, pw, ph);

      if (res) {
        mercBandEl.textContent = state.family === "karney"
          ? "Conformal b/a = " + state.karney.ba.toFixed(2)
          : state.family === "cpa"
            ? "WGS84 CPA Tracks"
            : state.family === "los"
              ? (res.losInfo && res.losInfo.visible ? "3D LOS Visible" : "3D LOS Occluded")
              : "|\u03C6| \u2264 " + res.phiMaxDeg.toFixed(1) + "\u00B0";
        // Clairaut turning latitude band shading
        if (state.family !== "karney" && state.family !== "cpa" && state.family !== "los" && res.phiMaxDeg < 81.8) {
          const yTop = mercY(res.phiMaxDeg);
          const yBot = mercY(-res.phiMaxDeg);
          ctx.fillStyle = "rgba(56, 189, 248, 0.065)";
          ctx.fillRect(pad.l, yTop, pw, yBot - yTop);
          ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(pad.l, yTop); ctx.lineTo(pad.l + pw, yTop);
          ctx.moveTo(pad.l, yBot); ctx.lineTo(pad.l + pw, yBot);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      // Grid lines & labels
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (const lat of [-75, -60, -30, 0, 30, 60, 75]) {
        const y = mercY(lat);
        ctx.strokeStyle = lat === 0 ? "rgba(112, 164, 228, 0.65)" : "rgba(48, 82, 132, 0.34)";
        ctx.lineWidth = lat === 0 ? 1.1 : 0.75;
        ctx.setLineDash(lat === 0 ? [5, 4] : []);
        ctx.beginPath();
        ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = lat === 0 ? "#94a3b8" : "#64748b";
        ctx.textAlign = "right";
        ctx.fillText((lat > 0 ? "+" : lat < 0 ? "\u2212" : "") + Math.abs(lat) + "\u00B0", pad.l - 5, y + 3.5);
      }
      for (const lon of [-180, -120, -60, 0, 60, 120, 180]) {
        const x = mercX(lon);
        ctx.strokeStyle = lon === 0 ? "rgba(96, 145, 206, 0.48)" : "rgba(48, 82, 132, 0.30)";
        ctx.lineWidth = 0.75;
        ctx.beginPath();
        ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph);
        ctx.stroke();
        ctx.fillStyle = lon === 0 ? "#94a3b8" : "#64748b";
        ctx.textAlign = "center";
        const lbl = lon === 0 ? "0\u00B0" : (lon < 0 ? "\u2212" : "") + Math.abs(lon) + "\u00B0";
        ctx.fillText(lbl, x, pad.t + ph + 15);
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, pw, ph);
      ctx.clip();

      // Natural Earth 110m landmasses & coastlines in exact ellipsoidal Mercator (Λ, ψ(φ))
      if (earthLand && state.showLand && isEarthLike()) {
        ctx.fillStyle = "rgba(38, 76, 128, 0.36)";
        ctx.beginPath();
        for (let r = 0; r < earthLand.length; r++) {
          const ll = earthLand[r].latLon;
          const cnt = earthLand[r].count;
          for (let i = 0; i < cnt; i++) {
            const x = mercX(ll[2 * i]);
            const y = mercY(Math.max(-82.5, Math.min(82.5, ll[2 * i + 1])));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.closePath();
        }
        ctx.fill();

        ctx.strokeStyle = "rgba(128, 182, 238, 0.50)";
        ctx.lineWidth = 0.9;
        ctx.lineJoin = "round";
        ctx.beginPath();
        for (let r = 0; r < earthLand.length; r++) {
          const ll = earthLand[r].latLon;
          const cnt = earthLand[r].count;
          let open = false;
          for (let i = 0; i < cnt; i++) {
            const lo = ll[2 * i];
            const la = ll[2 * i + 1];
            if (la <= -83.0) {
              open = false;
              continue;
            }
            const x = mercX(lo);
            const y = mercY(Math.min(82.5, la));
            if (!open) { ctx.moveTo(x, y); open = true; }
            else { ctx.lineTo(x, y); }
          }
        }
        ctx.stroke();
      }

      const drawMercLine = (pts, style, width, dash) => {
        if (!pts || pts.length < 2) return;
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        ctx.setLineDash(dash || []);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        let open = false;
        let prevLon = 0;
        for (let i = 0; i < pts.length; i++) {
          const [lat, lon] = pts[i];
          if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 84.0) {
            open = false;
            continue;
          }
          const x = mercX(lon), y = mercY(lat);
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

      if (res) {
        drawMercLine(res.geodExt, "rgba(56, 189, 248, 0.24)", 1.3, [5, 5]);
        drawMercLine(res.rhumbExt, "rgba(245, 158, 11, 0.24)", 1.3, [5, 5]);

        drawMercLine(res.geodMain, "rgba(56, 189, 248, 0.24)", 6.5);
        drawMercLine(res.geodMain, "#38bdf8", 2.4);
        drawMercLine(res.geodMain, "rgba(224, 242, 254, 0.45)", 0.85);

        drawMercLine(res.rhumbMain, "rgba(245, 158, 11, 0.24)", 6.5);
        drawMercLine(res.rhumbMain, "#f59e0b", 2.4);
        drawMercLine(res.rhumbMain, "rgba(254, 243, 199, 0.45)", 0.85);

        if (res.cpaInfo) {
          drawMercLine(res.cpaInfo.cpaMinChord, "rgba(16, 185, 129, 0.34)", 5.0);
          drawMercLine(res.cpaInfo.cpaMinChord, "#10b981", 2.0, [5, 4]);
          drawMercLine(res.cpaInfo.cpaNowChord, "rgba(226, 232, 240, 0.82)", 1.6, [3, 4]);
        }
        if (res.losInfo) {
          const losCol = res.losInfo.visible ? "#10b981" : "#f43f5e";
          drawMercLine(res.geodMain, losCol, 2.2, res.losInfo.visible ? [] : [6, 4]);
        }

        // Synced crosshair lines (drawn beneath markers)
        if (hover.active && Math.abs(hover.lat) <= 82.0) {
          const hx = mercX(hover.lon), hy = mercY(hover.lat);
          ctx.strokeStyle = "rgba(226, 232, 240, 0.28)";
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(pad.l, hy); ctx.lineTo(pad.l + pw, hy);
          ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph);
          ctx.stroke();
          ctx.setLineDash([]);
          if (hover.hitIdx < 0 && !hover.epId) {
            ctx.strokeStyle = "rgba(226, 232, 240, 0.80)";
            ctx.lineWidth = 1.15;
            ctx.beginPath();
            ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
            ctx.stroke();
          }
        }

        // Intersections
        res.hits.forEach((hit, idx) => {
          if (hit.isLiveRow || hit.isMetaRow) return;
          if (Math.abs(hit.lat) > 84.0) return;
          const px = mercX(hit.lon), py = mercY(hit.lat);
          const sel = idx === state.selectedHit;
          const isHov = hover.active && hover.hitIdx === idx;
          const isAlert = Boolean(hit.alert);
          const lbl = hit.label || String(idx + 1);
          ctx.fillStyle = isAlert
            ? ((sel || isHov) ? "rgba(251, 113, 133, 0.44)" : "rgba(251, 113, 133, 0.28)")
            : ((sel || isHov) ? "rgba(52, 211, 153, 0.38)" : "rgba(52, 211, 153, 0.20)");
          ctx.beginPath();
          ctx.arc(px, py, (sel || isHov || isAlert) ? 14.5 : 9.5, 0, Math.PI * 2);
          ctx.fill();

          if (sel || isHov || isAlert) {
            ctx.strokeStyle = isAlert ? "rgba(253, 164, 175, 0.85)" : "rgba(110, 231, 183, 0.80)";
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            ctx.arc(px, py, 9.0, 0, Math.PI * 2);
            ctx.stroke();
          }

          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = isAlert ? "#f43f5e" : "#10b981";
          ctx.lineWidth = (sel || isHov || isAlert) ? 2.5 : 1.9;
          ctx.beginPath();
          ctx.arc(px, py, (sel || isHov || isAlert) ? 5.2 : 4.0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          drawHaloText(ctx, lbl, px + 7.5, py - 6, isAlert ? "#fecdd3" : "#f8fafc", "left", 4.0);
        });

        // Clairaut ±φ_max micro-pills (drawn cleanly offset from curves with dark pill backing)
        if (state.family !== "karney" && state.family !== "cpa" && state.family !== "los" && res.phiMaxDeg < 81.8) {
          const drawClairautPill = (text, lineY, preferAbove) => {
            ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
            const tw = ctx.measureText(text).width;
            const pillW = Math.ceil(tw) + 10;
            const pillH = 15;
            let py = preferAbove ? lineY - pillH - 4 : lineY + 4;
            if (py < pad.t + 4) py = lineY + 4;
            if (py + pillH > pad.t + ph - 4) py = lineY - pillH - 4;
            py = Math.max(pad.t + 4, Math.min(pad.t + ph - pillH - 4, py));
            let px = pad.l + pw - pillW - 5;
            // Flip to left side if any crossing or endpoint sits near right-edge pill
            const blockedRight = res.hits.concat(res.endpoints).some((pt) => {
              if (Math.abs(pt.lat) > 84.0) return false;
              const mx = mercX(pt.lon), my = mercY(pt.lat);
              return mx > px - 14 && my >= py - 10 && my <= py + pillH + 10;
            });
            if (blockedRight) px = pad.l + 5;
            ctx.fillStyle = "rgba(7, 14, 28, 0.86)";
            ctx.strokeStyle = "rgba(148, 197, 248, 0.30)";
            ctx.lineWidth = 0.9;
            ctx.beginPath();
            ctx.roundRect(px, py, pillW, pillH, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = "rgba(186, 224, 255, 0.92)";
            ctx.textAlign = "left";
            ctx.fillText(text, px + 5, py + 10.5);
          };
          drawClairautPill("+\u03C6max " + res.phiMaxDeg.toFixed(1) + "\u00B0", mercY(res.phiMaxDeg), true);
          drawClairautPill("\u2212\u03C6max " + res.phiMaxDeg.toFixed(1) + "\u00B0", mercY(-res.phiMaxDeg), false);
        }

        // Draggable endpoint pins
        for (const ep of res.endpoints) {
          if (Math.abs(ep.lat) > 84.0) continue;
          const px = mercX(ep.lon), py = mercY(ep.lat);
          const isActive = (pinDrag && pinDrag.pins.some((p) => p.id === ep.id)) || (hover.active && hover.epId === ep.id);
          const r = isActive ? 7.5 : 5.5;

          // Subtle grab halo
          ctx.fillStyle = ep.kind === "geod"
            ? (isActive ? "rgba(56, 189, 248, 0.34)" : "rgba(56, 189, 248, 0.16)")
            : (isActive ? "rgba(245, 158, 11, 0.34)" : "rgba(245, 158, 11, 0.16)");
          ctx.beginPath();
          ctx.arc(px, py, isActive ? 13.5 : 9.0, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = ep.col;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = isActive ? 2.2 : 1.6;
          ctx.beginPath();
          if (ep.shape === "diamond") {
            ctx.moveTo(px, py - r - 1.2);
            ctx.lineTo(px + r + 1.2, py);
            ctx.lineTo(px, py + r + 1.2);
            ctx.lineTo(px - r - 1.2, py);
            ctx.closePath();
          } else {
            ctx.arc(px, py, r, 0, Math.PI * 2);
          }
          ctx.fill();
          ctx.stroke();

          if (isActive || ep.locked) {
            ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
            drawHaloText(ctx, ep.tag, px, py - 11, "#f8fafc", "center");
          }
        }
      }

      ctx.restore();

      // Plot frame
      ctx.strokeStyle = "rgba(56, 102, 163, 0.55)";
      ctx.lineWidth = 1;
      ctx.strokeRect(pad.l, pad.t, pw, ph);
    }

    function positionTooltip(tipEl, stageEl, px, py, html) {
      tipEl.innerHTML = html;
      tipEl.classList.add("visible");
      tipEl.setAttribute("aria-hidden", "false");
      const sw = stageEl.clientWidth || 520;
      const sh = stageEl.clientHeight || 386;
      const tw = tipEl.offsetWidth || 160;
      const th = tipEl.offsetHeight || 44;
      let left = px + 14;
      let top = py - th - 12;
      if (left + tw > sw - 8) left = px - tw - 14;
      if (left < 8) left = 8;
      if (top < 8) top = py + 14;
      if (top + th > sh - 8) top = Math.max(8, sh - th - 8);
      tipEl.style.transform = "translate3d(" + Math.round(left) + "px," + Math.round(top) + "px,0)";
    }

    function hideTooltips() {
      globeTipEl.classList.remove("visible");
      globeTipEl.setAttribute("aria-hidden", "true");
      mercTipEl.classList.remove("visible");
      mercTipEl.setAttribute("aria-hidden", "true");
    }

    function updateHoverUI() {
      const res = state.lastResult;
      const rows = hitsBodyEl.querySelectorAll("tr.dex-hit-row");
      rows.forEach((tr, i) => {
        tr.classList.toggle("hovered", hover.active && hover.hitIdx === i);
      });

      if (!hover.active || !res || hover.source === "table") {
        hideTooltips();
        return;
      }

      let html = "";
      if (hover.hitIdx >= 0 && res.hits[hover.hitIdx]) {
        const h = res.hits[hover.hitIdx];
        const dotCol = h.alert ? "#f43f5e" : "#10b981";
        if (h.isCpaRow) {
          html =
            '<div class="dex-tip-head"><span class="dex-tip-dot" style="background:' + dotCol + ';"></span>' + h.label + " &middot; " + h.role + "</div>" +
            "<div>" + fmtLatHemi(h.lat, 3) + ", " + fmtLonHemi(h.lon, 3) + "</div>" +
            '<div class="dex-tip-sub">sep ' + fmtDist(h.sr) + " &middot; " + h.statusText + "</div>";
        } else if (h.isLosRow) {
          html =
            '<div class="dex-tip-head"><span class="dex-tip-dot" style="background:' + dotCol + ';"></span>' + h.label + " &middot; " + h.role + "</div>" +
            "<div>" + fmtLatHemi(h.lat, 3) + ", " + fmtLonHemi(h.lon, 3) + "</div>" +
            '<div class="dex-tip-sub">' + h.col2Text + " &middot; " + h.col3Text + "</div>";
        } else if (h.isUnitA) {
          html =
            '<div class="dex-tip-head"><span class="dex-tip-dot" style="background:' + dotCol + ';"></span>Crossing ' + h.label + " &middot; " + h.role + "</div>" +
            "<div>" + fmtLatHemi(h.lat, 3) + ", " + fmtLonHemi(h.lon, 3) + "</div>" +
            '<div class="dex-tip-sub">s<sub>1</sub> ' + h.sg.toFixed(3) + " a &middot; s<sub>2</sub> " + h.sr.toFixed(3) + " a</div>" +
            '<div class="dex-tip-sub">midpoint cost ' + h.costA.toFixed(3) + " a &middot; click to focus</div>";
        } else {
          const s1Lbl = state.family === "two_geod" ? "s<sub>1</sub>" : "s<sub>g</sub>";
          const s2Lbl = state.family === "two_geod" ? "s<sub>2</sub>" : "s<sub>r</sub>";
          html =
            '<div class="dex-tip-head"><span class="dex-tip-dot" style="background:' + dotCol + ';"></span>Crossing #' + (hover.hitIdx + 1) + "</div>" +
            "<div>" + fmtLatHemi(h.lat, 3) + ", " + fmtLonHemi(h.lon, 3) + "</div>" +
            '<div class="dex-tip-sub">' + s1Lbl + " " + fmtDist(h.sg) + " &middot; " + s2Lbl + " " + fmtDist(h.sr) + "</div>" +
            '<div class="dex-tip-sub">gap ' + fmtGap(h.gap) + " &middot; click to focus</div>";
        }
      } else if (hover.epId) {
        const ep = res.endpoints.find((p) => p.id === hover.epId);
        if (ep) {
          const co = res.endpoints.filter((p) => Math.abs(p.lat - ep.lat) < 0.05 && Math.abs(p.lon - ep.lon) < 0.05);
          const tag = co.map((p) => p.tag).join(" / ");
          html =
            '<div class="dex-tip-head"><span class="dex-tip-dot" style="background:' + ep.col + ';"></span>' + (ep.shape === "diamond" ? "Midpoint " : "Pin ") + tag + "</div>" +
            "<div>" + fmtLatHemi(ep.lat, 2) + ", " + fmtLonHemi(ep.lon, 2) + "</div>" +
            (hover.source === "mercator" && !ep.locked
              ? '<div class="dex-tip-sub">Drag to move' + (co.length > 1 ? " (Shift: detach)" : "") + "</div>"
              : "");
        }
      } else {
        html =
          '<div class="dex-tip-head">' + fmtLatHemi(hover.lat, 2) + ", " + fmtLonHemi(hover.lon, 2) + "</div>" +
          '<div class="dex-tip-sub">Synced Globe &harr; Mercator</div>';
      }

      if (!html) {
        hideTooltips();
        return;
      }
      if (hover.source === "globe") {
        mercTipEl.classList.remove("visible");
        positionTooltip(globeTipEl, globeStage, hover.px, hover.py, html);
      } else if (hover.source === "mercator") {
        globeTipEl.classList.remove("visible");
        positionTooltip(mercTipEl, mercStage, hover.px, hover.py, html);
      }
    }

    function clearHover(redraw) {
      if (!hover.active) return;
      hover.active = false;
      hover.source = null;
      hover.hitIdx = -1;
      hover.epId = null;
      hideTooltips();
      const rows = hitsBodyEl.querySelectorAll("tr.dex-hit-row.hovered");
      rows.forEach((tr) => tr.classList.remove("hovered"));
      if (redraw && state.lastResult) {
        drawGlobe(state.lastResult);
        drawMercator(state.lastResult);
      }
    }

    function renderTableAndStats(res) {
      if (res.karneyInfo) {
        const ki = res.karneyInfo;
        stCountEl.textContent = ki.breaks ? "Breaks (R < Q)" : "Holds (Q < R)";
        stCountEl.className = "dex-stat-val " + (ki.breaks ? "dex-c-err" : "dex-c-ok");
        stGapEl.innerHTML = ki.costQ.toFixed(3) + ' <span class="dex-unit">vs</span> ' + ki.costR.toFixed(3) + ' <span class="dex-unit">a</span>';
        stGapEl.className = "dex-stat-val " + (ki.breaks ? "dex-c-err" : "dex-c-ok");
      } else if (res.cpaInfo) {
        const ci = res.cpaInfo;
        stCountEl.innerHTML = fmtDistHtml(ci.distCpa);
        stCountEl.className = "dex-stat-val " + (ci.distCpa < 10000 ? "dex-c-err" : "dex-c-ok");
        const mins = ci.tCpa / 60.0;
        const hrs = Math.floor(mins / 60);
        const rem = mins - hrs * 60;
        stGapEl.innerHTML = hrs > 0
          ? hrs + '<span class="dex-unit">h</span> ' + rem.toFixed(1) + ' <span class="dex-unit">m</span>'
          : mins.toFixed(1) + ' <span class="dex-unit">min</span>';
        stGapEl.className = "dex-stat-val dex-c-geod";
      } else if (res.losInfo) {
        const li = res.losInfo;
        stCountEl.textContent = li.visible ? "Visible \u2713" : "Occluded";
        stCountEl.className = "dex-stat-val " + (li.visible ? "dex-c-ok" : "dex-c-err");
        const sign = li.clearance >= 0 ? "+" : "\u2212";
        stGapEl.innerHTML = sign + fmtDistHtml(Math.abs(li.clearance));
        stGapEl.className = "dex-stat-val " + (li.visible ? "dex-c-ok" : "dex-c-err");
      } else {
        stCountEl.textContent = String(res.hits.length);
        stCountEl.className = "dex-stat-val" + (res.hits.length > 0 ? " dex-c-ok" : "");
        const maxGap = res.hits.length ? Math.max(...res.hits.map((h) => h.gap)) : NaN;
        stGapEl.innerHTML = res.hits.length ? fmtGapHtml(maxGap) : "\u2014";
        stGapEl.className = "dex-stat-val" + (res.hits.length > 0 ? " dex-c-ok" : "");
      }
      stTimeEl.innerHTML = fmtTimeHtml(res.solveUs);
      stExtraLblEl.innerHTML = res.extraLbl;
      stExtraEl.innerHTML = res.extraHtml;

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
        if (h.isCpaRow) {
          tr.innerHTML =
            "<td><strong>" + h.label + "</strong></td>" +
            "<td>" + fmtDeg(h.lat) + "</td>" +
            "<td>" + fmtDeg(h.lon) + "</td>" +
            "<td>" + fmtDist(h.sg) + "</td>" +
            "<td>" + fmtDist(h.sr) + "</td>" +
            "<td>" + h.statusText + "</td>";
        } else if (h.isLosRow) {
          const stHtml = h.alert
            ? '<span class="dex-c-err"><strong>' + h.col3Text + "</strong></span>"
            : h.col3Text;
          tr.innerHTML =
            "<td><strong>" + h.label + "</strong></td>" +
            "<td>" + fmtDeg(h.lat) + "</td>" +
            "<td>" + fmtDeg(h.lon) + "</td>" +
            "<td>" + h.col1Text + "</td>" +
            "<td>" + h.col2Text + "</td>" +
            "<td>" + stHtml + "</td>";
        } else if (h.isUnitA) {
          const badge = h.alert
            ? '<span class="dex-c-err"><strong>' + h.costA.toFixed(3) + " a</strong> (closer!)</span>"
            : h.costA.toFixed(3) + " a";
          tr.innerHTML =
            "<td><strong>" + h.label + "</strong></td>" +
            "<td>" + fmtDeg(h.lat) + "</td>" +
            "<td>" + fmtDeg(h.lon) + "</td>" +
            "<td>" + h.sg.toFixed(3) + " a</td>" +
            "<td>" + h.sr.toFixed(3) + " a</td>" +
            "<td>" + badge + "</td>";
        } else {
          tr.innerHTML =
            "<td><strong>" + (idx + 1) + "</strong></td>" +
            "<td>" + fmtDeg(h.lat) + "</td>" +
            "<td>" + fmtDeg(h.lon) + "</td>" +
            "<td>" + fmtDist(h.sg) + "</td>" +
            "<td>" + fmtDist(h.sr) + "</td>" +
            "<td>" + fmtGap(h.gap) + "</td>";
        }
        tr.addEventListener("mouseenter", () => {
          hover = { active: true, source: "table", lat: h.lat, lon: h.lon, hitIdx: idx, epId: null, px: 0, py: 0 };
          drawGlobe(state.lastResult);
          drawMercator(state.lastResult);
          updateHoverUI();
        });
        tr.addEventListener("mouseleave", () => {
          if (hover.source === "table") clearHover(true);
        });
        tr.addEventListener("click", () => {
          selectHit(idx, false);
        });
        hitsBodyEl.appendChild(tr);
      });
    }

    function selectHit(idx, scrollTable) {
      const res = state.lastResult;
      if (!res || !res.hits[idx]) return;
      state.selectedHit = idx;
      const h = res.hits[idx];
      const rows = hitsBodyEl.querySelectorAll("tr.dex-hit-row");
      rows.forEach((tr, i) => tr.classList.toggle("selected", i === idx));
      if (scrollTable && rows[idx]) {
        rows[idx].scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
      drawMercator(res);
      animateGlobeTo(Math.max(-85, Math.min(85, h.lat)), h.lon, Math.max(state.view.zoom, 1.15), 420);
    }

    function drawAll() {
      if (!state.lastResult) {
        drawGlobe(null);
        drawMercator(null);
        return;
      }
      drawGlobe(state.lastResult);
      drawMercator(state.lastResult);
      renderTableAndStats(state.lastResult);
      updateHoverUI();
    }

    function recomputeAndDraw(interactive) {
      if (!wasm) {
        drawAll();
        return;
      }
      state.lastResult = recompute(Boolean(interactive));
      drawAll();
    }

    function buildPythonSnippet() {
      if (state.family === "cpa") {
        const c = state.cpa;
        return [
          "import dromic",
          "",
          "t_cpa, dist_cpa, lat1_cpa, lon1_cpa, lat2_cpa, lon2_cpa = dromic.geodesic_cpa(",
          "    " + c.lat1 + ", " + c.lon1 + ", " + c.azi1 + ", " + c.v1 + ",  # craft 1 (lat, lon, hdg_deg, speed_mps)",
          "    " + c.lat2 + ", " + c.lon2 + ", " + c.azi2 + ", " + c.v2 + ",  # craft 2 (lat, lon, hdg_deg, speed_mps)",
          "    t_max=" + (c.tMaxMin * 60) + ",",
          ")",
          "print(f'CPA at t={t_cpa/60:.2f} min  min_sep={dist_cpa/1e3:.2f} km')",
          "print(f'  Craft 1: ({lat1_cpa:.6f}, {lon1_cpa:.6f})  Craft 2: ({lat2_cpa:.6f}, {lon2_cpa:.6f})')",
        ].join("\n");
      }
      if (state.family === "los") {
        const L = state.los;
        const ell = ELLIPSOIDS[state.ellKey];
        if (state.ellKey === "wgs84") {
          return [
            "import dromic",
            "",
            "vis, clearance_m, slant_m = dromic.geodetic_line_of_sight(",
            "    " + L.lat1 + ", " + L.lon1 + ", " + (L.h1Km * 1000) + ",  # observer (lat, lon, h_m)",
            "    " + L.lat2 + ", " + L.lon2 + ", " + (L.h2Km * 1000) + ",  # target (lat, lon, h_m)",
            ")",
            "azi, elev, _ = dromic.geodetic_to_aer(" + L.lat2 + ", " + L.lon2 + ", " + (L.h2Km * 1000) + ", " + L.lat1 + ", " + L.lon1 + ", " + (L.h1Km * 1000) + ")",
            "h_slant, h_ground, dip = dromic.geodetic_horizon(" + L.lat1 + ", " + L.lon1 + ", " + (L.h1Km * 1000) + ", azi)",
            "print(f'Visible={vis}  clearance={clearance_m/1e3:+.2f} km  slant={slant_m/1e3:.2f} km  el={elev:.2f} deg (dip {dip:.2f} deg)')",
          ].join("\n");
        }
        return [
          "import dromic",
          "",
          "ell = " + ell.py,
          "vis, clearance_m, slant_m = ell.geodetic_line_of_sight_scalar(",
          "    " + L.lat1 + ", " + L.lon1 + ", " + (L.h1Km * 1000) + ",  # observer (lat, lon, h_m)",
          "    " + L.lat2 + ", " + L.lon2 + ", " + (L.h2Km * 1000) + ",  # target (lat, lon, h_m)",
          ")",
          "azi, _, _ = ell.geodesic_inverse(" + L.lat1 + ", " + L.lon1 + ", " + L.lat2 + ", " + L.lon2 + ")",
          "h_slant, h_ground, dip = ell.geodetic_horizon_scalar(" + L.lat1 + ", " + L.lon1 + ", " + (L.h1Km * 1000) + ", azi)",
          "print(f'Visible={vis}  clearance={clearance_m/1e3:+.2f} km  slant={slant_m/1e3:.2f} km  dip={dip:.2f} deg')",
        ].join("\n");
      }
      if (state.family === "karney") {
        const k = state.karney;
        const ki = state.lastResult && state.lastResult.karneyInfo;
        return [
          "# Karney (2024) geodesic-segment conjecture — DOI 10.5281/zenodo.25857906",
          "# Machine-checked in Lean 4 (Crossings.karney_iff): holds for -1 <= f < 1 (b/a <= 2),",
          "# fails for every f < -1 (b/a > 2), e.g. f = -1.5 (b/a = 2.5).",
          "# Current Explorer state: b/a = " + k.ba.toFixed(3) + " (f = " + (1 - k.ba).toFixed(3) + "), Q = (" + k.latQ + ", " + k.lonQ + "), azi = (" + k.azi1 + ", " + k.azi2 + ")",
          ki ? "# Midpoint costs: Q = " + ki.costQ.toFixed(3) + " a vs R = " + ki.costR.toFixed(3) + " a (" + (ki.breaks ? "COUNTEREXAMPLE: R < Q" : "holds: Q < R") + ")" : "",
          "import dromic",
          "",
          "# On WGS84 (f = 1/298.257, well inside b/a <= 2), Karney's conjecture is proved:",
          "lat, lon, s1, s2 = dromic.geodesic_segment_intersect(",
          "    -35.0, -65.0, 40.0, 65.0,   # unique shortest-path segment 1",
          "    35.0, -60.0, -35.0, 60.0,   # unique shortest-path segment 2",
          ")",
          "print(f'WGS84 crossing: ({lat:.6f}, {lon:.6f})  s1={s1/1e3:.2f} km  s2={s2/1e3:.2f} km')",
        ].filter(Boolean).join("\n");
      }
      if (state.family === "two_geod") {
        if (state.mode === "segment") {
          const s = state.seg;
          return [
            "import dromic",
            "",
            "lat, lon, s1, s2 = dromic.geodesic_segment_intersect(",
            "    " + s.gla1 + ", " + s.glo1 + ", " + s.gla2 + ", " + s.glo2 + ",  # geodesic segment 1",
            "    " + s.rla1 + ", " + s.rlo1 + ", " + s.rla2 + ", " + s.rlo2 + ",  # geodesic segment 2",
            ")",
            "print(f'Crossing: ({lat:.6f}, {lon:.6f})  s1={s1/1e3:.2f} km  s2={s2/1e3:.2f} km')",
          ].join("\n");
        }
        const u = state.unb;
        if (state.mode === "closest") {
          return [
            "import dromic",
            "",
            "lat, lon, s1, s2 = dromic.geodesic_intersect(",
            "    " + u.gla + ", " + u.glo + ", " + u.gazi + ",  # geodesic 1 (lat, lon, azi)",
            "    " + u.rla + ", " + u.rlo + ", " + u.razi + ",  # geodesic 2 (lat, lon, azi)",
            ")",
            "print(f'Closest crossing: ({lat:.6f}, {lon:.6f})  s1={s1/1e3:.2f} km  s2={s2/1e3:.2f} km')",
          ].join("\n");
        }
        const r = state.range;
        return [
          "import dromic",
          "",
          "lats, lons, s1, s2 = dromic.geodesic_intersections_within(",
          "    " + u.gla + ", " + u.glo + ", " + u.gazi + ",  # geodesic 1",
          "    " + u.rla + ", " + u.rlo + ", " + u.razi + ",  # geodesic 2",
          "    s1_max=" + (r.sMaxKm * 1000) + ", s2_max=" + (r.sMaxKm * 1000) + ",",
          "    s1_min=" + (r.sMinKm * 1000) + ", s2_min=" + (r.sMinKm * 1000) + ", max_hits=" + r.maxHits + ",",
          ")",
          "for i in range(len(lats)):",
          "    print(f'#{i+1}: ({lats[i]:.6f}, {lons[i]:.6f})  s1={s1[i]/1e3:.2f} km  s2={s2[i]/1e3:.2f} km')",
        ].join("\n");
      }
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

    function hitTestGlobe(px, py) {
      const res = state.lastResult;
      if (!res) return { hitIdx: -1, epId: null };
      let bestHit = -1, bestDist = 14.5;
      res.hits.forEach((h, i) => {
        if (h.isLiveRow || h.isMetaRow) return;
        const [gx, gy, gz] = projectGlobe(h.lat, h.lon);
        if (gz < -0.02) return;
        const d = Math.hypot(px - gx, py - gy);
        if (d < bestDist) { bestDist = d; bestHit = i; }
      });
      if (bestHit >= 0) return { hitIdx: bestHit, epId: null };
      let bestEp = null, bestEpD = 12.0;
      for (const ep of res.endpoints) {
        const [gx, gy, gz] = projectGlobe(ep.lat, ep.lon);
        if (gz < -0.02) continue;
        const d = Math.hypot(px - gx, py - gy);
        if (d < bestEpD) { bestEpD = d; bestEp = ep.id; }
      }
      return { hitIdx: -1, epId: bestEp };
    }

    function hitTestMerc(px, py) {
      const res = state.lastResult;
      if (!res) return { hitIdx: -1, epId: null };
      // Check draggable endpoint pins first so co-located route endpoints remain draggable
      let bestEp = null, bestEpD = 14.5;
      for (const ep of res.endpoints) {
        if (Math.abs(ep.lat) > 84.0) continue;
        const d = Math.hypot(px - mercX(ep.lon), py - mercY(ep.lat));
        if (d < bestEpD) { bestEpD = d; bestEp = ep.id; }
      }
      if (bestEp) return { hitIdx: -1, epId: bestEp };
      let bestHit = -1, bestDist = 14.5;
      res.hits.forEach((h, i) => {
        if (h.isLiveRow || h.isMetaRow) return;
        if (Math.abs(h.lat) > 84.0) return;
        const d = Math.hypot(px - mercX(h.lon), py - mercY(h.lat));
        if (d < bestDist) { bestDist = d; bestHit = i; }
      });
      return { hitIdx: bestHit, epId: null };
    }

    // Globe pointer interaction: drag to rotate, hover crosshair, click crossing to focus
    globeCanvas.addEventListener("pointerdown", (ev) => {
      cancelGlobeAnim();
      globeCanvas.setPointerCapture(ev.pointerId);
      globeCanvas.classList.add("is-dragging");
      globeDrag = {
        x: ev.clientX, y: ev.clientY,
        lat: state.view.lat, lon: state.view.lon,
        moved: false,
      };
    });
    globeCanvas.addEventListener("pointermove", (ev) => {
      const rect = globeCanvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      if (globeDrag) {
        const dx = ev.clientX - globeDrag.x;
        const dy = ev.clientY - globeDrag.y;
        if (Math.hypot(dx, dy) > 3) {
          globeDrag.moved = true;
          clearHover(false);
        }
        const sens = 0.36 / state.view.zoom;
        state.view.lon = wrapLon(globeDrag.lon - dx * sens);
        state.view.lat = Math.max(-88, Math.min(88, globeDrag.lat + dy * sens));
        if (state.lastResult) drawGlobe(state.lastResult);
        return;
      }
      if (!state.lastResult) return;
      const ht = hitTestGlobe(px, py);
      if (ht.hitIdx >= 0) {
        const h = state.lastResult.hits[ht.hitIdx];
        hover = { active: true, source: "globe", lat: h.lat, lon: h.lon, hitIdx: ht.hitIdx, epId: null, px, py };
        globeCanvas.style.cursor = "pointer";
      } else if (ht.epId) {
        const ep = state.lastResult.endpoints.find((p) => p.id === ht.epId);
        hover = { active: true, source: "globe", lat: ep.lat, lon: ep.lon, hitIdx: -1, epId: ht.epId, px, py };
        globeCanvas.style.cursor = "grab";
      } else {
        const geo = unprojectGlobe(px, py);
        if (geo) {
          hover = { active: true, source: "globe", lat: geo.lat, lon: geo.lon, hitIdx: -1, epId: null, px, py };
          globeCanvas.style.cursor = "grab";
        } else {
          globeCanvas.style.cursor = "default";
          clearHover(true);
          return;
        }
      }
      drawGlobe(state.lastResult);
      drawMercator(state.lastResult);
      updateHoverUI();
    });
    const endGlobeDrag = (ev) => {
      if (!globeDrag) return;
      const wasClick = !globeDrag.moved;
      globeDrag = null;
      globeCanvas.classList.remove("is-dragging");
      if (wasClick && ev && state.lastResult) {
        const rect = globeCanvas.getBoundingClientRect();
        const ht = hitTestGlobe(ev.clientX - rect.left, ev.clientY - rect.top);
        if (ht.hitIdx >= 0) selectHit(ht.hitIdx, true);
      }
    };
    globeCanvas.addEventListener("pointerup", endGlobeDrag);
    globeCanvas.addEventListener("pointercancel", () => {
      globeDrag = null;
      globeCanvas.classList.remove("is-dragging");
    });
    globeCanvas.addEventListener("pointerleave", () => {
      if (!globeDrag && hover.source === "globe") clearHover(true);
    });

    // Mercator pointer interaction: direct endpoint pin dragging + hover crosshair + click crossing
    mercCanvas.addEventListener("pointerdown", (ev) => {
      if (!state.lastResult) return;
      const rect = mercCanvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      const ht = hitTestMerc(px, py);
      if (ht.epId) {
        const primary = state.lastResult.endpoints.find((p) => p.id === ht.epId);
        if (!primary || primary.locked) return;
        stopPlay();
        const pins = ev.shiftKey
          ? [primary]
          : state.lastResult.endpoints.filter(
              (p) => Math.abs(p.lat - primary.lat) < 0.05 && Math.abs(p.lon - primary.lon) < 0.05
            );
        mercCanvas.setPointerCapture(ev.pointerId);
        pinDrag = { pins, primaryId: primary.id, moved: false, sx: px, sy: py };
        mercCanvas.style.cursor = "grabbing";
        hover = { active: true, source: "mercator", lat: primary.lat, lon: primary.lon, hitIdx: -1, epId: primary.id, px, py };
        drawMercator(state.lastResult);
        updateHoverUI();
      } else if (ht.hitIdx >= 0) {
        selectHit(ht.hitIdx, true);
      }
    });
    mercCanvas.addEventListener("pointermove", (ev) => {
      if (!state.lastResult) return;
      const rect = mercCanvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      if (pinDrag) {
        if (Math.hypot(px - pinDrag.sx, py - pinDrag.sy) > 2) pinDrag.moved = true;
        const geo = unprojectMerc(px, py, true);
        if (!geo) return;
        const latR = cleanZero(Math.round(geo.lat * 20) / 20, 1e-6);
        const lonR = cleanZero(Math.round(geo.lon * 20) / 20, 1e-6);
        for (const pin of pinDrag.pins) {
          state[pin.target][pin.latKey] = latR;
          state[pin.target][pin.lonKey] = lonR;
          if (pin.target === "unb") unbDirtySinceSeg = true;
        }
        state.selectedHit = -1;
        hover = { active: true, source: "mercator", lat: latR, lon: lonR, hitIdx: -1, epId: pinDrag.primaryId, px, py };
        syncHeroControl();
        syncFineTuneInputs();
        updateStatusChrome();
        recomputeAndDraw(true);
        return;
      }
      const ht = hitTestMerc(px, py);
      if (ht.epId) {
        const ep = state.lastResult.endpoints.find((p) => p.id === ht.epId);
        hover = { active: true, source: "mercator", lat: ep.lat, lon: ep.lon, hitIdx: -1, epId: ht.epId, px, py };
        mercCanvas.style.cursor = ep.locked ? "default" : "grab";
      } else if (ht.hitIdx >= 0) {
        const h = state.lastResult.hits[ht.hitIdx];
        hover = { active: true, source: "mercator", lat: h.lat, lon: h.lon, hitIdx: ht.hitIdx, epId: null, px, py };
        mercCanvas.style.cursor = "pointer";
      } else {
        const geo = unprojectMerc(px, py, false);
        if (geo) {
          hover = { active: true, source: "mercator", lat: geo.lat, lon: geo.lon, hitIdx: -1, epId: null, px, py };
          mercCanvas.style.cursor = "crosshair";
        } else {
          mercCanvas.style.cursor = "default";
          clearHover(true);
          return;
        }
      }
      drawGlobe(state.lastResult);
      drawMercator(state.lastResult);
      updateHoverUI();
    });
    const endPinDrag = () => {
      if (!pinDrag) return;
      pinDrag = null;
      mercCanvas.style.cursor = "grab";
      recomputeAndDraw(false);
    };
    mercCanvas.addEventListener("pointerup", endPinDrag);
    mercCanvas.addEventListener("pointercancel", endPinDrag);
    mercCanvas.addEventListener("pointerleave", () => {
      if (!pinDrag && hover.source === "mercator") clearHover(true);
    });

    // Globe floating HUD controls
    document.getElementById("dex-zoom-in").addEventListener("click", () => {
      animateGlobeTo(state.view.lat, state.view.lon, Math.min(3.5, state.view.zoom * 1.25), 220);
    });
    document.getElementById("dex-zoom-out").addEventListener("click", () => {
      animateGlobeTo(state.view.lat, state.view.lon, Math.max(0.75, state.view.zoom / 1.25), 220);
    });
    document.getElementById("dex-center").addEventListener("click", () => {
      if (state.lastResult && state.lastResult.hits.length) {
        const h = state.lastResult.hits[Math.floor(state.lastResult.hits.length / 2)];
        animateGlobeTo(Math.max(-85, Math.min(85, h.lat)), h.lon, 1.08, 420);
      } else {
        const p = PRESETS[state.presetKey];
        animateGlobeTo(p.view.lat, p.view.lon, p.view.zoom, 420);
      }
    });

    // Copy Python snippet
    copyBtn.addEventListener("click", async () => {
      const code = buildPythonSnippet();
      try {
        await navigator.clipboard.writeText(code);
        copyIcoEl.innerHTML = SVG_CHECK;
        copyLblEl.textContent = "Copied!";
        setTimeout(() => {
          copyIcoEl.innerHTML = SVG_COPY;
          copyLblEl.textContent = "Copy Python";
        }, 1400);
      } catch (_) {
        window.prompt("Copy Python snippet:", code);
      }
    });

    // Preset pills
    for (const btn of presetBtns) {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset, true));
    }

    // Play / Pause button
    playBtn.addEventListener("click", () => {
      if (playAnim.running) stopPlay();
      else startPlay();
    });

    // Contextual Hero Slider
    heroSliderEl.addEventListener("input", () => {
      stopPlay();
      const h = activeHeroSpec();
      const v = Number(heroSliderEl.value);
      if (!Number.isFinite(v)) return;
      h.set(state, v);
      if (state.mode !== "segment") unbDirtySinceSeg = true;
      heroValEl.textContent = h.fmt(v);
      updateHeroTrack(v, h);
      playAnim.val = v;
      state.selectedHit = -1;
      syncFineTuneInputs();
      updateStatusChrome();
      recomputeAndDraw(true);
    });
    heroSliderEl.addEventListener("change", () => {
      recomputeAndDraw(false);
    });

    // Fine-Tune drawer toggle
    const toggleDrawer = (forceOpen) => {
      const willOpen = forceOpen === undefined ? ftDrawerEl.hidden : Boolean(forceOpen);
      ftDrawerEl.hidden = !willOpen;
      ftToggleBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    };
    ftToggleBtn.addEventListener("click", () => toggleDrawer());
    ellBadgeEl.addEventListener("click", () => toggleDrawer(true));
    landToggleBtn.addEventListener("click", () => {
      if (!isEarthLike()) return;
      state.showLand = !state.showLand;
      updateStatusChrome();
      drawGlobe(state.lastResult);
      drawMercator(state.lastResult);
    });

    // Keep curves geometrically identical when switching between Finite Segments and Unbounded/Within
    function syncModeGeometry(prevMode, nextMode) {
      if (!wasm || state.family === "karney" || state.family === "cpa" || state.family === "los" || prevMode === nextMode) return;
      const ell = state.family === "two_geod" ? ELLIPSOIDS.wgs84 : ELLIPSOIDS[state.ellKey];
      const { a, f } = ell;
      const ex = wasm.ex;
      const scale = a / 6378137.0;

      if (prevMode === "segment" && nextMode !== "segment") {
        const s = state.seg;
        const ok1 = ex.dromic_geodesic_inverse(a, f, s.gla1, s.glo1, s.gla2, s.glo2);
        const gInv = ok1 ? wasm.readF64(3) : null;
        let azi2 = state.unb.razi;
        if (state.family === "two_geod") {
          if (ex.dromic_geodesic_inverse(a, f, s.rla1, s.rlo1, s.rla2, s.rlo2)) {
            azi2 = wasm.readF64(3)[0];
          }
        } else if (ex.dromic_rhumb_inverse(a, f, s.rla1, s.rlo1, s.rla2, s.rlo2)) {
          azi2 = wasm.readF64(2)[0];
        }
        if (gInv && Number.isFinite(gInv[0])) {
          state.unb.gla = s.gla1;
          state.unb.glo = s.glo1;
          state.unb.gazi = Number(wrap360(gInv[0]).toFixed(4));
          if (nextMode === "within" && Number.isFinite(gInv[2])) {
            state.range.sMinKm = Math.min(state.range.sMinKm, 0);
            const needKm = Math.ceil((gInv[2] / 1000.0 + 1000.0) / 500.0) * 500;
            state.range.sMaxKm = Math.max(state.range.sMaxKm, Math.min(60000, needKm));
          }
        }
        if (Number.isFinite(azi2)) {
          state.unb.rla = s.rla1;
          state.unb.rlo = s.rlo1;
          state.unb.razi = Number(wrap360(azi2).toFixed(4));
        }
        unbDirtySinceSeg = false;
      } else if (prevMode !== "segment" && nextMode === "segment" && unbDirtySinceSeg) {
        const u = state.unb;
        const hits = (state.lastResult && state.lastResult.hits) || [];
        const maxSpan = 16000e3 * scale;
        const pickSpan = (vals) => {
          const finite = vals.filter((x) => Number.isFinite(x) && Math.abs(x) <= maxSpan);
          if (!finite.length) return [0, 10000e3 * scale];
          let lo = Math.min(0, ...finite);
          let hi = Math.max(0, ...finite);
          const pad = 1200e3 * scale;
          lo -= pad;
          hi += pad;
          if (hi - lo > maxSpan) {
            const c = finite[0];
            lo = c - 0.45 * maxSpan;
            hi = c + 0.45 * maxSpan;
          }
          return [lo, hi];
        };
        const [g0, g1] = pickSpan(hits.map((h) => h.sg));
        const [r0, r1] = pickSpan(hits.map((h) => h.sr));
        if (ex.dromic_geodesic_direct(a, f, u.gla, u.glo, u.gazi, g0)) {
          const p = wasm.readF64(3);
          state.seg.gla1 = Number(p[0].toFixed(2));
          state.seg.glo1 = Number(p[1].toFixed(2));
        }
        if (ex.dromic_geodesic_direct(a, f, u.gla, u.glo, u.gazi, g1)) {
          const p = wasm.readF64(3);
          state.seg.gla2 = Number(p[0].toFixed(2));
          state.seg.glo2 = Number(p[1].toFixed(2));
        }
        const dir2 = state.family === "two_geod" ? ex.dromic_geodesic_direct : ex.dromic_rhumb_direct;
        const nRead2 = state.family === "two_geod" ? 3 : 2;
        if (dir2(a, f, u.rla, u.rlo, u.razi, r0)) {
          const p = wasm.readF64(nRead2);
          if (Math.abs(p[0]) < 89.5) {
            state.seg.rla1 = Number(p[0].toFixed(2));
            state.seg.rlo1 = Number(p[1].toFixed(2));
          }
        }
        if (dir2(a, f, u.rla, u.rlo, u.razi, r1)) {
          const p = wasm.readF64(nRead2);
          if (Math.abs(p[0]) < 89.5) {
            state.seg.rla2 = Number(p[0].toFixed(2));
            state.seg.rlo2 = Number(p[1].toFixed(2));
          }
        }
      }
    }

    // Mode tabs inside Fine-Tune
    for (const btn of tabBtns) {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        const nextMode = btn.dataset.mode;
        if (nextMode === state.mode) return;
        stopPlay();
        syncModeGeometry(state.mode, nextMode);
        state.mode = nextMode;
        state.selectedHit = -1;
        rebuildControls();
        recomputeAndDraw(false);
      });
    }

    // Ellipsoid chips inside Fine-Tune
    for (const btn of ellBtns) {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.ellKey = btn.dataset.ell;
        updateStatusChrome();
        recomputeAndDraw(false);
        animateShapeTo(targetVisualC(state.ellKey), 280);
      });
    }

    // Reset preset button inside Fine-Tune
    resetBtn.addEventListener("click", () => applyPreset(state.presetKey, true));

    // Resize listener + ResizeObserver for silky live scaling on window dock/undock
    let resizeRaf = 0;
    let stageObserver = null;
    const redrawForResize = () => {
      resizeRaf = 0;
      if (!root.isConnected) {
        window.removeEventListener("resize", onResize);
        if (stageObserver) stageObserver.disconnect();
        stopPlay();
        cancelGlobeAnim();
        cancelShapeAnim();
        return;
      }
      if (state.lastResult) {
        drawGlobe(state.lastResult);
        drawMercator(state.lastResult);
      } else {
        drawGlobe(null);
        drawMercator(null);
      }
    };
    const onResize = () => {
      if (!resizeRaf) resizeRaf = requestAnimationFrame(redrawForResize);
    };
    window.addEventListener("resize", onResize);
    if (typeof ResizeObserver !== "undefined") {
      stageObserver = new ResizeObserver(onResize);
      if (globeCanvas.parentElement) stageObserver.observe(globeCanvas.parentElement);
      if (mercCanvas.parentElement) stageObserver.observe(mercCanvas.parentElement);
    }

    // Initialize default preset immediately
    applyPreset("trans_eq", false);

    getEarthLand().then((rings) => {
      if (!rings) return;
      earthLand = rings;
      if (root.isConnected) {
        drawGlobe(state.lastResult);
        drawMercator(state.lastResult);
      }
    });

    getWasm()
      .then((mod) => {
        wasm = mod;
        const kb = Math.round(mod.byteLength / 1024);
        badgeEl.className = "dex-badge dex-badge-ready";
        badgeEl.dataset.state = "ready";
        badgeEl.title = "dromic-core WebAssembly (" + kb + " KB) — running locally at 60 FPS";
        badgeTextEl.textContent = "WASM Ready";
        recomputeAndDraw(false);
      })
      .catch((err) => {
        badgeEl.className = "dex-badge dex-badge-err";
        badgeEl.dataset.state = "error";
        badgeTextEl.textContent = "WASM Error";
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
