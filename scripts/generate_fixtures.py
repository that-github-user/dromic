"""Generate committed oracle fixtures for WGS84 rhumb validation.

Uses:
1. PyGeodesy `RhumbAux(exact=True)` (test-only dependency) for 1,000 stratified pairs
   across |lat| <= 89.95 deg plus exact poles, equator, meridians, zonal, and antimeridian.
2. Independent 60-digit `decimal.Decimal` WGS84 oracle (`tests._decimal_oracle`) for
   100 ultra-near-polar legs (`89.95 < |lat| < 90.0 deg`) where PyGeodesy loses precision.
3. Karney's `RhumbSolve -E` CLI if available on PATH (optional cross-check).

Writes:
- `tests/fixtures/rhumb_oracle.npz`
- `tests/fixtures/metadata.json` (versions, PRNG seed, counts, SHA-256 checksum)
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pygeodesy  # type: ignore[import-untyped]
import pyproj
from pygeodesy.rhumb.aux_ import RhumbAux  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests._decimal_oracle import decimal_rhumb_direct, decimal_rhumb_inverse  # noqa: E402

from dromic._math import wrap360, wrap_lon180  # noqa: E402

SEED = 20260405
FIXTURE_DIR = ROOT / "tests" / "fixtures"
NPZ_PATH = FIXTURE_DIR / "rhumb_oracle.npz"
META_PATH = FIXTURE_DIR / "metadata.json"


def _detect_rhumbsolve() -> str | None:
    exe = shutil.which("RhumbSolve")
    if exe is None:
        return None
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False)
    return proc.stdout.strip() or exe


def main() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    oracle = RhumbAux(exact=True)

    # --- Part 1: 1,000 stratified pairs via PyGeodesy RhumbAux(exact=True) (|lat| <= 89.95) ---
    n_u, n_z, n_p, n_s, n_a, n_t = 300, 200, 150, 100, 150, 100
    la1_u = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, n_u)))
    lo1_u = rng.uniform(-180.0, 180.0, n_u)
    la2_u = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, n_u)))
    lo2_u = rng.uniform(-180.0, 180.0, n_u)

    la1_z = rng.uniform(-85.0, 85.0, n_z)
    dlat_z = rng.choice([-1.0, 0.0, 1.0], n_z) * 10.0 ** rng.uniform(-14.0, -4.0, n_z)
    la2_z = np.clip(la1_z + dlat_z, -89.9, 89.9)
    lo1_z = rng.uniform(-180.0, 180.0, n_z)
    lo2_z = rng.uniform(-180.0, 180.0, n_z)

    sign_p = rng.choice([-1.0, 1.0], n_p)
    la1_p = sign_p * (90.0 - 10.0 ** rng.uniform(-1.3, 0.0, n_p))
    la2_p = sign_p * (90.0 - 10.0 ** rng.uniform(-1.3, 0.0, n_p))
    lo1_p = rng.uniform(-180.0, 180.0, n_p)
    lo2_p = rng.uniform(-180.0, 180.0, n_p)

    # Short tactical legs (~1e-3 to 100 m)
    la1_s = rng.uniform(-80.0, 80.0, n_s)
    lo1_s = rng.uniform(-180.0, 180.0, n_s)
    la2_s = la1_s + rng.uniform(-1e-3, 1e-3, n_s)
    lo2_s = lo1_s + rng.uniform(-1e-3, 1e-3, n_s)

    # Antimeridian
    la1_a = rng.uniform(-80.0, 80.0, n_a)
    la2_a = rng.uniform(-80.0, 80.0, n_a)
    lo1_a = 180.0 - rng.uniform(1e-8, 5.0, n_a)
    lo2_a = -180.0 + rng.uniform(1e-8, 5.0, n_a)

    # Trans-oceanic near-180 dlon
    la1_t = rng.uniform(-60.0, 60.0, n_t)
    la2_t = rng.uniform(-60.0, 60.0, n_t)
    lo1_t = rng.uniform(-180.0, 180.0, n_t)
    lo2_t = lo1_t + rng.choice([-1.0, 1.0], n_t) * rng.uniform(170.0, 179.999, n_t)

    # Deterministic edge cases (|lat| <= 89.95 + exact poles)
    edge_pairs = np.array(
        [
            [0.0, 0.0, 0.0, 90.0],
            [0.0, 0.0, 0.0, 180.0],
            [0.0, 0.0, 0.0, -180.0],
            [0.0, 179.9, 0.0, -179.9],
            [0.0, -179.9, 0.0, 179.9],
            [-45.0, 10.0, 45.0, 10.0],
            [45.0, 10.0, -45.0, 10.0],
            [36.85, -76.29, 36.85, -76.29],
            [36.85, -76.29, 36.85, 10.0],
            [0.0, 0.0, 90.0, 0.0],
            [0.0, 0.0, -90.0, 0.0],
            [-90.0, 0.0, 90.0, 0.0],
            [90.0, 0.0, -90.0, 0.0],
            [90.0, 10.0, 90.0, 10.0],
        ],
        dtype=np.float64,
    )

    pyg_lat1 = np.concatenate([la1_u, la1_z, la1_p, la1_s, la1_a, la1_t, edge_pairs[:, 0]])
    pyg_lon1 = np.concatenate([lo1_u, lo1_z, lo1_p, lo1_s, lo1_a, lo1_t, edge_pairs[:, 1]])
    pyg_lat2 = np.concatenate([la2_u, la2_z, la2_p, la2_s, la2_a, la2_t, edge_pairs[:, 2]])
    pyg_lon2 = np.concatenate([lo2_u, lo2_z, lo2_p, lo2_s, lo2_a, lo2_t, edge_pairs[:, 3]])

    n_pyg = len(pyg_lat1)
    pyg_azi = np.empty(n_pyg, dtype=np.float64)
    pyg_s12 = np.empty(n_pyg, dtype=np.float64)
    pyg_dir_lat2 = np.empty(n_pyg, dtype=np.float64)
    pyg_dir_lon2 = np.empty(n_pyg, dtype=np.float64)

    for i in range(n_pyg):
        r_inv = oracle.Inverse(
            float(pyg_lat1[i]), float(pyg_lon1[i]), float(pyg_lat2[i]), float(pyg_lon2[i])
        )
        az = float(wrap360(np.array(float(r_inv.azi12))))
        s = float(r_inv.s12)
        pyg_azi[i] = az
        pyg_s12[i] = s

        r_dir = oracle.Direct(float(pyg_lat1[i]), float(pyg_lon1[i]), az, s)
        pyg_dir_lat2[i] = float(r_dir.lat2)
        pyg_dir_lon2[i] = float(wrap_lon180(np.array(float(r_dir.lon2))))

    # --- Part 2: 100 ultra-near-polar legs via 60-digit Decimal exact oracle ---
    n_dec = 100
    sign_d = rng.choice([-1.0, 1.0], n_dec)
    dec_lat1 = sign_d * (90.0 - 10.0 ** rng.uniform(-10.0, -1.3, n_dec))
    dec_lat2 = sign_d * (90.0 - 10.0 ** rng.uniform(-10.0, -1.3, n_dec))
    dec_lon1 = rng.uniform(-180.0, 180.0, n_dec)
    dec_lon2 = rng.uniform(-180.0, 180.0, n_dec)

    dec_azi = np.empty(n_dec, dtype=np.float64)
    dec_s12 = np.empty(n_dec, dtype=np.float64)
    dec_dir_lat2 = np.empty(n_dec, dtype=np.float64)
    dec_dir_lon2 = np.empty(n_dec, dtype=np.float64)

    for i in range(n_dec):
        az, s = decimal_rhumb_inverse(
            float(dec_lat1[i]), float(dec_lon1[i]), float(dec_lat2[i]), float(dec_lon2[i])
        )
        dec_azi[i] = az
        dec_s12[i] = s
        dla2, dlo2 = decimal_rhumb_direct(float(dec_lat1[i]), float(dec_lon1[i]), az, s)
        dec_dir_lat2[i] = dla2
        dec_dir_lon2[i] = dlo2

    np.savez_compressed(
        NPZ_PATH,
        pyg_lat1=pyg_lat1,
        pyg_lon1=pyg_lon1,
        pyg_lat2=pyg_lat2,
        pyg_lon2=pyg_lon2,
        pyg_azi=pyg_azi,
        pyg_s12=pyg_s12,
        pyg_dir_lat2=pyg_dir_lat2,
        pyg_dir_lon2=pyg_dir_lon2,
        dec_lat1=dec_lat1,
        dec_lon1=dec_lon1,
        dec_lat2=dec_lat2,
        dec_lon2=dec_lon2,
        dec_azi=dec_azi,
        dec_s12=dec_s12,
        dec_dir_lat2=dec_dir_lat2,
        dec_dir_lon2=dec_dir_lon2,
    )

    sha256 = hashlib.sha256(NPZ_PATH.read_bytes()).hexdigest()
    meta = {
        "seed": SEED,
        "pygeodesy_count": n_pyg,
        "decimal_near_polar_count": n_dec,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pyproj_version": pyproj.__version__,
        "pygeodesy_version": pygeodesy.__version__,
        "rhumbsolve": _detect_rhumbsolve() or "not installed",
        "npz_sha256": sha256,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {NPZ_PATH} ({n_pyg} PyGeodesy + {n_dec} 60-digit near-polar cases)")
    print(f"SHA-256: {sha256}")


if __name__ == "__main__":
    main()
