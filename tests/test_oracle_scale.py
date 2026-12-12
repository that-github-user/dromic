"""Oracle fixture validation and >= 1.2e6 stratified global scale tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from tests._exact_wgs84_oracle import exact_wgs84_rhumb_inverse, surface_error_m

from dromic import rhumb_direct, rhumb_inverse
from dromic._math import ang_diff

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
NPZ_PATH = FIXTURE_DIR / "rhumb_oracle.npz"
META_PATH = FIXTURE_DIR / "metadata.json"


def test_committed_oracle_fixtures_and_cross_check() -> None:
    """Validate dromic and exact oracle against committed PyGeodesy & 60-digit fixtures."""
    assert NPZ_PATH.exists(), "Run scripts/generate_fixtures.py to generate fixtures"
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(NPZ_PATH.read_bytes()).hexdigest()
    assert actual_sha == meta["npz_sha256"], "Fixture SHA-256 mismatch"

    data = np.load(NPZ_PATH)

    # 1. PyGeodesy RhumbAux(exact=True) fixture (1,000 stratified + 14 edge cases)
    pyg_lat1 = data["pyg_lat1"]
    pyg_lon1 = data["pyg_lon1"]
    pyg_lat2 = data["pyg_lat2"]
    pyg_lon2 = data["pyg_lon2"]
    pyg_azi = data["pyg_azi"]
    pyg_s12 = data["pyg_s12"]
    pyg_dir_lat2 = data["pyg_dir_lat2"]
    pyg_dir_lon2 = data["pyg_dir_lon2"]

    azi, s12 = rhumb_inverse(pyg_lat1, pyg_lon1, pyg_lat2, pyg_lon2)
    s_err = np.abs(s12 - pyg_s12)
    non_zero = pyg_s12 > 0.0
    az_err = np.abs(ang_diff(azi[non_zero], pyg_azi[non_zero]))
    assert float(np.percentile(s_err, 95.0)) <= 1e-8
    assert float(np.max(s_err)) <= 2e-8
    # Note: PyGeodesy RhumbAux._Inverse4 subtracts psi2 - psi1 directly (without divided
    # differences), losing ~3e-9 deg on ~16 m short legs where dromic is exact (0.0 vs 60-digit).
    long_legs = pyg_s12 >= 100.0
    assert float(np.max(np.abs(ang_diff(azi[long_legs], pyg_azi[long_legs])))) <= 1e-9
    assert float(np.max(az_err)) <= 5e-9

    # Direct comparison (excluding exact poles where PyGeodesy/dromic may differ on lon2 NaN)
    non_pole = (np.abs(pyg_lat1) < 90.0) & (np.abs(pyg_lat2) < 90.0)
    d_lat2, d_lon2 = rhumb_direct(
        pyg_lat1[non_pole], pyg_lon1[non_pole], pyg_azi[non_pole], pyg_s12[non_pole]
    )
    dir_err = surface_error_m(d_lat2, d_lon2, pyg_dir_lat2[non_pole], pyg_dir_lon2[non_pole])
    assert float(np.percentile(dir_err, 95.0)) <= 1e-8
    assert float(np.max(dir_err)) <= 2.5e-8

    # Cross-check independent vectorized exact oracle against PyGeodesy fixture!
    ex_azi, ex_s12 = exact_wgs84_rhumb_inverse(
        pyg_lat1[non_pole], pyg_lon1[non_pole], pyg_lat2[non_pole], pyg_lon2[non_pole]
    )
    assert float(np.max(np.abs(ex_s12 - pyg_s12[non_pole]))) <= 2e-8
    long_np = pyg_s12[non_pole] >= 100.0
    assert float(np.max(np.abs(ang_diff(ex_azi[long_np], pyg_azi[non_pole][long_np])))) <= 1e-9
    # On ALL non-pole legs (including ~16 m short legs), dromic matches exact oracle to < 1e-12
    assert float(np.max(np.abs(ang_diff(azi[non_pole], ex_azi)))) <= 1e-12

    # 2. 60-digit Decimal exact ultra-near-polar fixture (89.95 < |lat| < 90.0 deg)
    dec_lat1 = data["dec_lat1"]
    dec_lon1 = data["dec_lon1"]
    dec_lat2 = data["dec_lat2"]
    dec_lon2 = data["dec_lon2"]
    dec_azi = data["dec_azi"]
    dec_s12 = data["dec_s12"]
    dec_dir_lat2 = data["dec_dir_lat2"]
    dec_dir_lon2 = data["dec_dir_lon2"]

    azi_np, s12_np = rhumb_inverse(dec_lat1, dec_lon1, dec_lat2, dec_lon2)
    assert float(np.max(np.abs(s12_np - dec_s12))) <= 1e-8
    assert float(np.max(np.abs(ang_diff(azi_np, dec_azi)))) <= 1e-9

    dlat_np, dlon_np = rhumb_direct(dec_lat1, dec_lon1, dec_azi, dec_s12)
    dir_np_err = surface_error_m(dlat_np, dlon_np, dec_dir_lat2, dec_dir_lon2)
    assert float(np.max(dir_np_err)) <= 1e-8

    # Cross-check vectorized exact oracle against 60-digit near-polar fixture!
    ex_azi_np, ex_s12_np = exact_wgs84_rhumb_inverse(dec_lat1, dec_lon1, dec_lat2, dec_lon2)
    assert float(np.max(np.abs(ex_s12_np - dec_s12))) <= 1e-8
    assert float(np.max(np.abs(ang_diff(ex_azi_np, dec_azi)))) <= 1e-9


def test_scale_1_2m_stratified_rhumb_inverse_and_direct() -> None:
    """Validate 1,200,000 stratified random pairs across 6 regimes against exact WGS84 oracle."""
    rng = np.random.default_rng(20260405)

    # 1. Global uniform: 300,000
    n_u = 300_000
    la1_u = np.rad2deg(np.arcsin(rng.uniform(-0.999999, 0.999999, n_u)))
    lo1_u = rng.uniform(-180.0, 180.0, n_u)
    la2_u = np.rad2deg(np.arcsin(rng.uniform(-0.999999, 0.999999, n_u)))
    lo2_u = rng.uniform(-180.0, 180.0, n_u)

    # 2. Near-zonal (including exact zonal dlat == 0 and tiny 1e-15..1e-4 deg): 250,000
    n_z = 250_000
    la1_z = rng.uniform(-85.0, 85.0, n_z)
    z_sign = rng.choice([-1.0, 0.0, 1.0], n_z, p=[0.4, 0.2, 0.4])
    dlat_z = z_sign * 10.0 ** rng.uniform(-15.0, -4.0, n_z)
    la2_z = np.clip(la1_z + dlat_z, -89.9, 89.9)
    lo1_z = rng.uniform(-180.0, 180.0, n_z)
    lo2_z = rng.uniform(-180.0, 180.0, n_z)

    # 3. High-latitude & ultra-near-polar (90 - |lat| in [1e-10, 1.0] deg): 250,000
    n_p = 250_000
    sign_p = rng.choice([-1.0, 1.0], n_p)
    la1_p = sign_p * (90.0 - 10.0 ** rng.uniform(-10.0, 0.0, n_p))
    la2_p = sign_p * (90.0 - 10.0 ** rng.uniform(-10.0, 0.0, n_p))
    lo1_p = rng.uniform(-180.0, 180.0, n_p)
    lo2_p = rng.uniform(-180.0, 180.0, n_p)

    # 4. Short tactical legs (1e-3 to 100 m): 150,000
    n_s = 150_000
    la1_s = rng.uniform(-80.0, 80.0, n_s)
    lo1_s = rng.uniform(-180.0, 180.0, n_s)
    la2_s = la1_s + rng.uniform(-1e-3, 1e-3, n_s)
    lo2_s = lo1_s + rng.uniform(-1e-3, 1e-3, n_s)

    # 5. Antimeridian crossings + multi-revolution wrap offsets: 150,000
    n_a = 150_000
    la1_a = rng.uniform(-80.0, 80.0, n_a)
    la2_a = rng.uniform(-80.0, 80.0, n_a)
    lo1_a = 180.0 - rng.uniform(1e-8, 5.0, n_a) + 360.0 * rng.integers(-2, 3, n_a)
    lo2_a = -180.0 + rng.uniform(1e-8, 5.0, n_a) + 360.0 * rng.integers(-2, 3, n_a)

    # 6. Trans-oceanic / near-antipodal longitude differences (170..179.999 deg): 100,000
    n_t = 100_000
    la1_t = rng.uniform(-75.0, 75.0, n_t)
    la2_t = rng.uniform(-75.0, 75.0, n_t)
    lo1_t = rng.uniform(-180.0, 180.0, n_t)
    lo2_t = lo1_t + rng.choice([-1.0, 1.0], n_t) * rng.uniform(170.0, 179.999, n_t)

    lat1 = np.concatenate([la1_u, la1_z, la1_p, la1_s, la1_a, la1_t])
    lon1 = np.concatenate([lo1_u, lo1_z, lo1_p, lo1_s, lo1_a, lo1_t])
    lat2 = np.concatenate([la2_u, la2_z, la2_p, la2_s, la2_a, la2_t])
    lon2 = np.concatenate([lo2_u, lo2_z, lo2_p, lo2_s, lo2_a, lo2_t])
    assert len(lat1) == 1_200_000

    # --- Validate rhumb_inverse on all 1,200,000 pairs ---
    azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)
    ref_azi, ref_s12 = exact_wgs84_rhumb_inverse(lat1, lon1, lat2, lon2)

    s_err = np.abs(s12 - ref_s12)
    az_err = np.abs(ang_diff(azi, ref_azi))

    assert np.all(np.isfinite(azi)) and np.all(np.isfinite(s12))
    assert np.all((azi >= 0.0) & (azi < 360.0))
    # Across 1.2M stratified pairs: p99 <= 10 nanometers, p99.9 <= 15 nanometers (~4 ULP at
    # 20,000 km), max <= 25 nanometers, and max azimuth error <= 1e-9 deg (actual ~2.3e-13 deg).
    assert float(np.percentile(s_err, 99.0)) <= 1e-8, (
        f"p99 s12 error {float(np.percentile(s_err, 99.0)):.3e} m > 10 nanometers"
    )
    assert float(np.percentile(s_err, 99.9)) <= 1.5e-8, (
        f"p99.9 s12 error {float(np.percentile(s_err, 99.9)):.3e} m > 15 nanometers"
    )
    assert float(np.max(s_err)) <= 2.5e-8, (
        f"max s12 error {float(np.max(s_err)):.3e} m > 25 nanometers"
    )
    assert float(np.max(az_err)) <= 1e-9, (
        f"max azi error {float(np.max(az_err)):.3e} deg > 1e-9 deg"
    )

    # --- Validate rhumb_direct on all 1,200,000 legs against true destination (lat2, lon2) ---
    got_lat2, got_lon2 = rhumb_direct(lat1, lon1, ref_azi, ref_s12)
    pos_err = surface_error_m(got_lat2, got_lon2, lat2, lon2)

    assert np.all(np.isfinite(got_lat2)) and np.all(np.isfinite(got_lon2))
    assert np.all((got_lon2 >= -180.0) & (got_lon2 < 180.0))
    assert float(np.percentile(pos_err, 95.0)) <= 1e-8, (
        f"p95 direct pos error {float(np.percentile(pos_err, 95.0)):.3e} m > 10 nanometers"
    )
    assert float(np.percentile(pos_err, 99.0)) <= 1.5e-8, (
        f"p99 direct pos error {float(np.percentile(pos_err, 99.0)):.3e} m > 15 nanometers"
    )
    assert float(np.max(pos_err)) <= 3.5e-8, (
        f"max direct pos error {float(np.max(pos_err)):.3e} m > 35 nanometers"
    )
