"""Test 1: the pure functions against BlueSky outputs (``golden/primitives.npz``).

Each check runs two times: plain JAX and ``jit``.

- Plain JAX must give the same bits as BlueSky.
- ``jit`` can differ by round-off, because the compiler uses other machine
  instructions for the same formula. The limits below are about 10 times the
  largest difference measured on 2026-12-02 (jax 0.12.1, CPU):
  distance 5.7e-14 NM, pressure 5.8e-11 Pa, density 6.7e-16 kg/m3,
  speeds 2.9e-12 m/s. Bearing, temperature and Mach conversions had no difference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from backend import at_least
from hijax_bluesky import aero, constants, geo, perf, polygon


@pytest.fixture(scope="module")
def prim(golden):
    return golden("primitives.npz")


JIT_LIMIT = {"distance": 1e-12, "pressure": 1e-9, "density": 1e-14, "speed": 1e-11}


class Runner:
    """Runs a function plain or with ``jit`` and compares with BlueSky."""

    def __init__(self, mode):
        self.mode = mode

    def __call__(self, f):
        return f if self.mode == "eager" else jax.jit(f)

    def check(self, got, ref, name, jit_limit=0.0):
        got = np.asarray(got)
        assert got.dtype == np.float64, f"{name}: dtype is {got.dtype}"
        diff = np.abs(got - ref)
        limit = at_least(0.0 if self.mode == "eager" else jit_limit)
        assert diff.max() <= limit, (
            f"{name} ({self.mode}): {np.sum(diff != 0)} of {ref.size} values differ, "
            f"largest difference {diff.max():.3e}, limit {limit:.1e}")


@pytest.fixture(params=["eager", "jit"])
def run(request):
    return Runner(request.param)


def test_constants_match_bluesky(prim):
    assert np.all(prim["lim_vmin"] == constants.A320_VMIN_CAS)
    assert np.all(prim["lim_vmax"] == constants.A320_VMAX_CAS)
    assert np.all(prim["lim_mmo"] == constants.A320_MMO)
    assert np.all(prim["lim_phase"] == 0)
    assert float(prim["aero_h"]) == constants.ALTITUDE
    assert float(prim["aero_casmach_thr"]) == constants.CASMACH_THRESHOLD


def test_kwikqdrdist(prim, run):
    qdr, dist = run(geo.kwikqdrdist)(
        prim["geo_lata"], prim["geo_lona"], prim["geo_latb"], prim["geo_lonb"])
    run.check(qdr, prim["geo_qdr"], "bearing")
    run.check(dist, prim["geo_dist_nm"], "distance", JIT_LIMIT["distance"])


def test_atmosphere(prim, run):
    p, rho, temp = run(aero.vatmos)(jnp.asarray([float(prim["aero_h"])]))
    run.check(p, prim["aero_p"], "pressure", JIT_LIMIT["pressure"])
    run.check(rho, prim["aero_rho"], "density", JIT_LIMIT["density"])
    run.check(temp, prim["aero_temp"], "temperature")


@pytest.mark.parametrize("name", ["vtas2cas", "vcas2tas", "vtas2mach", "vcasormach2tas"])
def test_speed_conversions(prim, run, name):
    h = float(prim["aero_h"])
    got = run(getattr(aero, name))(prim["aero_spd"], h)
    run.check(got, prim[f"aero_{name}"], name, 0.0 if name == "vtas2mach" else JIT_LIMIT["speed"])


def test_vmach2tas(prim, run):
    got = run(aero.vmach2tas)(prim["aero_mach_in"], float(prim["aero_h"]))
    run.check(got, prim["aero_vmach2tas"], "vmach2tas")


def test_speed_limits(prim, run):
    got = run(perf.limit_tas)(prim["lim_intent_tas"], float(prim["aero_h"]))
    run.check(got, prim["lim_allow_tas"], "limit_tas", JIT_LIMIT["speed"])


@pytest.mark.parametrize("kind,label", [(0, "random"), (1, "near edge"),
                                        (2, "on vertex"), (3, "on edge")])
def test_point_in_polygon(prim, run, kind, label):
    verts = np.nan_to_num(prim["poly_vertices"])
    pts = prim["poly_points"]
    f = run(jax.vmap(lambda v, n, x, y: polygon.point_in_polygon(x, y, v, n)))
    got = np.asarray(f(verts, prim["poly_nvert"], pts[..., 0], pts[..., 1]))
    mask = prim["poly_point_kind"] == kind
    wrong = int(np.sum(got[mask] != prim["poly_inside"][mask]))
    assert wrong == 0, f"{label}: {wrong} of {int(mask.sum())} points disagree with BlueSky"


def test_polygon_padding_changes_nothing(prim):
    verts = np.nan_to_num(prim["poly_vertices"])[0]
    n = int(prim["poly_nvert"][0])
    pts = prim["poly_points"][0]
    base = polygon.point_in_polygon(pts[:, 0], pts[:, 1], verts, n)
    more = np.concatenate([verts, np.full((5, 2), 123.0)])
    assert np.array_equal(base, polygon.point_in_polygon(pts[:, 0], pts[:, 1], more, n))


def test_xy_helpers_round_trip():
    lat = np.array([51.2, 52.0, 53.4])
    lon = np.array([2.5, 4.0, 6.1])
    x, y = geo.latlon_to_xy_km(lat, lon, 52.0, 4.0)
    lat2, lon2 = geo.xy_km_to_latlon(x, y, 52.0, 4.0)
    np.testing.assert_allclose(lat2, lat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(lon2, lon, rtol=0, atol=1e-12)
