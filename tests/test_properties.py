"""Hypothesis property-based tests for rhumb and geodesic sailing functions."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from tests._exact_wgs84_oracle import surface_error_m

from dromic import geodesic_direct, geodesic_inverse, rhumb_direct, rhumb_inverse
from dromic._math import ang_diff

_LAT = st.floats(min_value=-89.99, max_value=89.99, allow_nan=False, allow_infinity=False)
_LON = st.floats(min_value=-180.0, max_value=180.0, allow_nan=False, allow_infinity=False)
_AZI = st.floats(min_value=0.0, max_value=360.0, allow_nan=False, allow_infinity=False)


def _surf_err(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    return float(
        surface_error_m(np.array([lat_a]), np.array([lon_a]), np.array([lat_b]), np.array([lon_b]))[
            0
        ]
    )


@settings(max_examples=1000, deadline=None)
@given(lat1=_LAT, lon1=_LON, lat2=_LAT, lon2=_LON)
def test_property_rhumb_direct_inverse_roundtrip(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> None:
    """rhumb_direct(*rhumb_inverse(p1, p2)) recovers p2 across the globe."""
    azi, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)
    assert 0.0 <= float(azi) < 360.0
    assert float(s12) >= 0.0

    got_lat2, got_lon2 = rhumb_direct(lat1, lon1, float(azi), float(s12))
    assert -90.0 <= float(got_lat2) <= 90.0
    assert -180.0 <= float(got_lon2) < 180.0
    err = _surf_err(float(got_lat2), float(got_lon2), lat2, lon2)
    assert err <= 5e-8, f"roundtrip error {err:.3e} m on {(lat1, lon1, lat2, lon2)}"


@settings(max_examples=1000, deadline=None)
@given(lat1=_LAT, lon1=_LON, lat2=_LAT, lon2=_LON)
def test_property_rhumb_distance_symmetry_and_reverse_course(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> None:
    """Rhumb distance is symmetric and reversed leg has opposite course (+180 mod 360)."""
    azi12, s12 = rhumb_inverse(lat1, lon1, lat2, lon2)
    azi21, s21 = rhumb_inverse(lat2, lon2, lat1, lon1)

    assert abs(float(s12) - float(s21)) <= 1e-8

    dlon = float(ang_diff(np.array(lon1), np.array(lon2)))
    # Exclude coincident points and exact ±180 opposite meridians where sign tie-break applies
    if float(s12) > 1e-3 and abs(abs(dlon) - 180.0) > 1e-9:
        expected_rev = (float(azi12) + 180.0) % 360.0
        az_err = abs(float(ang_diff(np.array(azi21), np.array(expected_rev))))
        assert az_err <= 1e-8, f"reverse azi err {az_err:.3e} deg"


@settings(max_examples=1000, deadline=None)
@given(
    lat1=_LAT,
    lon1=_LON,
    lat2=_LAT,
    lon2=_LON,
    k1=st.integers(min_value=-3, max_value=3),
    k2=st.integers(min_value=-3, max_value=3),
)
def test_property_rhumb_antimeridian_wrap_invariance(
    lat1: float, lon1: float, lat2: float, lon2: float, k1: int, k2: int
) -> None:
    """Adding multiples of 360 deg to longitudes leaves rhumb distance and course invariant."""
    lon1_w = lon1 + 360.0 * k1
    lon2_w = lon2 + 360.0 * k2
    # Only test exact float64 representable wraps (no input quantization shift from adding 360*k)
    shift1 = abs(float(ang_diff(np.array(lon1), np.array(lon1_w))))
    shift2 = abs(float(ang_diff(np.array(lon2), np.array(lon2_w))))
    assume(shift1 == 0.0 and shift2 == 0.0)

    azi_a, s_a = rhumb_inverse(lat1, lon1, lat2, lon2)
    azi_b, s_b = rhumb_inverse(lat1, lon1_w, lat2, lon2_w)

    assert abs(float(s_a) - float(s_b)) <= 1e-8
    dlon = float(ang_diff(np.array(lon1), np.array(lon2)))
    if float(s_a) > 1e-2 and abs(abs(dlon) - 180.0) > 1e-9:
        assert abs(float(ang_diff(np.array(azi_a), np.array(azi_b)))) <= 1e-9


@settings(max_examples=1000, deadline=None)
@given(
    lat1=st.floats(min_value=-70.0, max_value=70.0, allow_nan=False, allow_infinity=False),
    lon1=_LON,
    azi=_AZI,
    s12=st.floats(min_value=0.0, max_value=1_500_000.0, allow_nan=False, allow_infinity=False),
)
def test_property_rhumb_negative_s12_reversal(
    lat1: float, lon1: float, azi: float, s12: float
) -> None:
    """rhumb_direct(..., azi, -s12) matches rhumb_direct(..., (azi + 180) % 360, +s12)."""
    la_neg, lo_neg = rhumb_direct(lat1, lon1, azi, -s12)
    la_rev, lo_rev = rhumb_direct(lat1, lon1, (azi + 180.0) % 360.0, s12)
    assert math.isfinite(float(la_neg)) and math.isfinite(float(lo_neg))
    err = _surf_err(float(la_neg), float(lo_neg), float(la_rev), float(lo_rev))
    assert err <= 1e-8


@settings(max_examples=1000, deadline=None)
@given(lat1=_LAT, lon1=_LON, lat2=_LAT, lon2=_LON)
def test_property_geodesic_roundtrip_and_symmetry(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> None:
    """Geodesic distance is symmetric and direct(inverse(p1, p2)) recovers p2."""
    az1, az2, s12 = geodesic_inverse(lat1, lon1, lat2, lon2)
    _, _, s21 = geodesic_inverse(lat2, lon2, lat1, lon1)

    assert 0.0 <= float(az1) < 360.0 and 0.0 <= float(az2) < 360.0
    assert abs(float(s12) - float(s21)) <= 2e-8

    got_lat2, got_lon2, got_az2 = geodesic_direct(lat1, lon1, float(az1), float(s12))
    assert -180.0 <= float(got_lon2) < 180.0
    assert 0.0 <= float(got_az2) < 360.0
    err = _surf_err(float(got_lat2), float(got_lon2), lat2, lon2)
    assert err <= 1e-6  # < 1 micrometer across all global pairs including near-antipodal
