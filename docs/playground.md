---
title: Interactive Python Playground
description: Run pure-Python dromic directly in your browser via Pyodide WebAssembly for nanometer-accurate WGS84 geodesic, rhumb line, and intersection calculations.
---

# Interactive Playground

Run `dromic` directly in your browser — no server or local Python installation required.
Because the core `dromic` package is a pure-Python `py3-none-any` wheel with a single
runtime dependency (`numpy>=2.0`), it installs via `micropip` inside
[Pyodide](https://pyodide.org/) (WebAssembly Python) and executes locally on your machine
with nanometer-accurate ellipsoidal precision.

!!! note "First-run download"
    Click **Initialize & Run** (or press `Ctrl+Enter` in the editor) to load Pyodide,
    NumPy, and the latest pure-Python `dromic` wheel from PyPI. Subsequent runs in the
    same tab are instant.

<div id="dromic-playground" class="dromic-pg">
  <div class="dromic-pg-toolbar">
    <label for="dromic-pg-preset" class="dromic-pg-label">Example:</label>
    <select id="dromic-pg-preset" class="dromic-pg-select">
      <option value="maritime">Maritime: Rhumb vs Geodesic (Norfolk &rarr; Southampton)</option>
      <option value="aviation">Aviation: Great-Circle Waypoints (JFK &rarr; LHR)</option>
      <option value="intersection">Loxodrome&ndash;Orthodrome Intersection</option>
      <option value="two_geodesics">Two Geodesics: All Crossings Within Range (v1.2.0)</option>
      <option value="mars">Custom Ellipsoid: Mars &amp; Sphere</option>
    </select>
    <button id="dromic-pg-run" type="button" class="md-button md-button--primary">
      Initialize &amp; Run
    </button>
    <span id="dromic-pg-status" class="dromic-pg-status" aria-live="polite">
      Idle (Pyodide not loaded yet)
    </span>
  </div>

  <textarea
    id="dromic-pg-code"
    class="dromic-pg-editor"
    spellcheck="false"
    rows="18"
    aria-label="Python code editor"
  ></textarea>

  <div class="dromic-pg-output-header">Output</div>
  <pre id="dromic-pg-output" class="dromic-pg-output">Click "Initialize &amp; Run" to execute the snippet in Pyodide.</pre>
</div>

<style>
.dromic-pg {
  border: 1px solid var(--md-default-fg-color--lightest, #ccc);
  border-radius: 6px;
  padding: 0.9rem;
  margin: 1rem 0 1.5rem;
  background: var(--md-default-bg-color, transparent);
}
.dromic-pg-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  margin-bottom: 0.75rem;
}
.dromic-pg-label {
  font-weight: 600;
  font-size: 0.85rem;
}
.dromic-pg-select {
  padding: 0.35rem 0.55rem;
  border-radius: 4px;
  border: 1px solid var(--md-default-fg-color--lighter, #999);
  background: var(--md-code-bg-color, #f5f5f5);
  color: var(--md-default-fg-color, inherit);
  font-size: 0.85rem;
  max-width: 100%;
}
.dromic-pg-status {
  font-size: 0.8rem;
  color: var(--md-default-fg-color--light, #666);
  margin-left: auto;
}
.dromic-pg-editor {
  width: 100%;
  box-sizing: border-box;
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.85rem;
  line-height: 1.45;
  padding: 0.75rem;
  border-radius: 4px;
  border: 1px solid var(--md-default-fg-color--lightest, #ccc);
  background: var(--md-code-bg-color, #f5f5f5);
  color: var(--md-code-fg-color, inherit);
  resize: vertical;
  tab-size: 4;
}
.dromic-pg-output-header {
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin: 0.75rem 0 0.25rem;
  color: var(--md-default-fg-color--light, #666);
}
.dromic-pg-output {
  margin: 0;
  padding: 0.75rem;
  min-height: 5rem;
  max-height: 22rem;
  overflow: auto;
  border-radius: 4px;
  border: 1px solid var(--md-default-fg-color--lightest, #ccc);
  background: var(--md-code-bg-color, #f5f5f5);
  color: var(--md-code-fg-color, inherit);
  font-family: var(--md-code-font-family, monospace);
  font-size: 0.82rem;
  line-height: 1.45;
  white-space: pre-wrap;
}
</style>

<script>
(function () {
  const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.4/full/";

  const PRESETS = {
    maritime: `import dromic

NMI = 1852.0
norfolk = (36.85, -76.29)
southampton = (50.90, -1.40)

rhumb_azi, rhumb_s = dromic.rhumb_inverse_scalar(*norfolk, *southampton)
geod_azi1, _, geod_s = dromic.geodesic_inverse_scalar(*norfolk, *southampton)

print(f"dromic {dromic.__version__} (backend: {dromic.get_backend()})")
print(f"Rhumb line : {rhumb_s / NMI:7.1f} nmi, constant course {rhumb_azi:.2f} deg")
print(f"Geodesic   : {geod_s / NMI:7.1f} nmi, initial course  {geod_azi1:.2f} deg")
print(f"Difference : {(rhumb_s - geod_s) / NMI:7.1f} nmi")

lats, lons = dromic.rhumb_intermediate(*norfolk, *southampton, n_points=5)
for i, (lat, lon) in enumerate(zip(lats.tolist(), lons.tolist())):
    print(f"  WP{i}: lat {lat:7.3f}, lon {lon:8.3f}")
`,
    aviation: `import numpy as np
import dromic

NMI = 1852.0
jfk = (40.6413, -73.7781)
lhr = (51.4700, -0.4543)

azi1, azi2, s12 = dromic.geodesic_inverse_scalar(*jfk, *lhr)
print(f"JFK -> LHR geodesic: {s12 / NMI:.1f} nmi")
print(f"Departure heading {azi1:.2f} deg -> arrival heading {azi2:.2f} deg")

lats, lons = dromic.geodesic_intermediate(*jfk, *lhr, n_points=6)
xtd, _ = dromic.geodesic_cross_track(*jfk, *lhr, lats, lons)
print(f"Max |cross-track| of samples: {np.abs(xtd).max():.3e} m")
for i, (lat, lon) in enumerate(zip(lats.tolist(), lons.tolist())):
    print(f"  {i}: lat {lat:7.3f}, lon {lon:8.3f}")
`,
    intersection: `import dromic

lat, lon, s_geod, s_rhumb = dromic.geodesic_rhumb_intersect(
    0.0, 0.0, 45.0,
    0.0, 2.0, 315.0,
)
print(f"Intersection: lat {lat:.6f}, lon {lon:.6f}")
print(f"  along geodesic: {s_geod / 1000.0:.3f} km")
print(f"  along rhumb   : {s_rhumb / 1000.0:.3f} km")

g_lat, g_lon, _ = dromic.geodesic_direct_scalar(0.0, 0.0, 45.0, s_geod)
r_lat, r_lon = dromic.rhumb_direct_scalar(0.0, 2.0, 315.0, s_rhumb)
print(f"  check geodesic: ({g_lat:.9f}, {g_lon:.9f})")
print(f"  check rhumb   : ({r_lat:.9f}, {r_lon:.9f})")
`,
    two_geodesics: `import dromic

# Search-free enumeration of all crossings of two WGS84 geodesics (v1.2.0)
lats, lons, s1, s2 = dromic.geodesic_intersections_within(
    0.0, 0.0, 45.0,          # geodesic 1: (lat, lon, azi)
    0.0, 2.0, 315.0,         # geodesic 2: (lat, lon, azi)
    s1_max=60_000_000.0,     # 60,000 km along geodesic 1
    s2_max=60_000_000.0,     # 60,000 km along geodesic 2
    sum_max=80_000_000.0,    # optional |s1| + |s2| <= 80,000 km
)
print(f"Found {len(lats)} crossings (ordered along geodesic 1):")
for i in range(len(lats)):
    print(f"  #{i + 1}: ({lats[i]:8.4f}, {lons[i]:9.4f})  s1={s1[i]/1e3:8.1f} km  s2={s2[i]/1e3:8.1f} km")
`,
    mars: `import dromic

mars = dromic.MARS
olympus_mons = (18.65, -133.8)
gale_crater = (-5.4, 137.8)

azi1, azi2, s_geod = mars.geodesic_inverse_scalar(*olympus_mons, *gale_crater)
r_azi, s_rhumb = mars.rhumb_inverse_scalar(*olympus_mons, *gale_crater)

print(f"{mars.name}: a = {mars.a:.1f} m, 1/f = {1.0 / mars.f:.3f}")
print(f"Olympus Mons -> Gale Crater:")
print(f"  geodesic: {s_geod / 1000.0:.2f} km (initial {azi1:.2f} deg, final {azi2:.2f} deg)")
print(f"  rhumb   : {s_rhumb / 1000.0:.2f} km (constant {r_azi:.2f} deg)")

sphere = dromic.Ellipsoid(6_371_000.0, 0.0, name="sphere")
q = sphere.geodesic_distance_scalar(0.0, 0.0, 0.0, 90.0)
print(f"Sphere quarter-equator: {q / 1000.0:.3f} km")
`,
  };

  let pyodidePromise = null;

  function loadPyodideScript() {
    if (window.loadPyodide) {
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = PYODIDE_INDEX_URL + "pyodide.js";
      script.onload = resolve;
      script.onerror = () => reject(new Error("Failed to load pyodide.js from jsDelivr CDN."));
      document.head.appendChild(script);
    });
  }

  async function ensurePyodide(setStatus) {
    if (window.__dromicPyodide) {
      return window.__dromicPyodide;
    }
    if (!pyodidePromise) {
      pyodidePromise = (async () => {
        setStatus("Loading Pyodide runtime...");
        await loadPyodideScript();
        const pyodide = await window.loadPyodide({ indexURL: PYODIDE_INDEX_URL });
        setStatus("Loading NumPy and micropip...");
        await pyodide.loadPackage(["numpy", "micropip"]);
        setStatus("Installing dromic from PyPI...");
        await pyodide.runPythonAsync('import micropip; await micropip.install("dromic")');
        window.__dromicPyodide = pyodide;
        return pyodide;
      })();
    }
    try {
      return await pyodidePromise;
    } catch (err) {
      pyodidePromise = null;
      throw err;
    }
  }

  function initPlayground() {
    const root = document.getElementById("dromic-playground");
    if (!root || root.dataset.bound === "1") {
      return;
    }
    root.dataset.bound = "1";

    const presetEl = document.getElementById("dromic-pg-preset");
    const codeEl = document.getElementById("dromic-pg-code");
    const runBtn = document.getElementById("dromic-pg-run");
    const statusEl = document.getElementById("dromic-pg-status");
    const outputEl = document.getElementById("dromic-pg-output");

    function setStatus(msg) {
      statusEl.textContent = msg;
    }

    codeEl.value = PRESETS[presetEl.value] || PRESETS.maritime;

    presetEl.addEventListener("change", () => {
      codeEl.value = PRESETS[presetEl.value] || "";
    });

    async function runCode() {
      runBtn.disabled = true;
      outputEl.textContent = "";
      try {
        const pyodide = await ensurePyodide(setStatus);
        runBtn.textContent = "Run";
        setStatus("Running...");
        pyodide.globals.set("__dromic_user_code__", codeEl.value);
        const result = await pyodide.runPythonAsync(`
import io, contextlib, traceback
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
    try:
        exec(compile(__dromic_user_code__, "<playground>", "exec"), {})
    except Exception:
        traceback.print_exc()
_buf.getvalue()
`);
        outputEl.textContent = result || "(no output)";
        setStatus("Ready");
      } catch (err) {
        outputEl.textContent = String(err);
        setStatus("Error");
      } finally {
        runBtn.disabled = false;
      }
    }

    runBtn.addEventListener("click", runCode);
    codeEl.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        ev.preventDefault();
        runCode();
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initPlayground);
  } else {
    initPlayground();
  }
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(initPlayground);
  }
})();
</script>
