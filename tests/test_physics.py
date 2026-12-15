"""Touch timing, frame-rate invariance, scale and slow-motion recovery on
synthetic tracks with known ground truth. No video or GPU needed."""

from __future__ import annotations

import numpy as np
import pytest

from juggle_cv.config import PhysicsConfig
from juggle_cv.physics import Fit, analyse_track, closest_approach, fit_poly, robust_diameter

from .synthetic import BALL_D_M, frame_times, make_juggle, sample_track

RATES = [10.0, 24.0, 25.0, 30.0, 50.0, 60.0, 120.0, 240.0, "vfr"]
# At 10 fps a real-time juggle of 0.35-0.9 m arcs has only ~5-8 samples per
# flight, below the 8 the pipeline requires; higher arcs are used there and the
# low-arc case is covered by test_low_frame_rate_is_flagged.
HEIGHTS = {10.0: (0.9, 1.5)}


def _run(rate, g_rel=1.0, seed=0, d_px=80.0, drop=0.1, noise=0.02, n=6, t_offset=0.0, heights=None):
    heights = heights or HEIGHTS.get(rate, (0.35, 0.9))
    truth, pos = make_juggle(n_touches=n, d_px=d_px, g_rel=g_rel, seed=seed, heights_m=heights)
    times = frame_times(rate, truth.contact_t[-1] + 0.05, seed)
    tr = sample_track(pos, times, d_px, noise_rel=noise, drop=drop, seed=seed)
    tr.t = tr.t + t_offset
    truth.contact_t = truth.contact_t + t_offset
    dt = float(np.median(np.diff(times)))
    res = analyse_track(tr, PhysicsConfig(), BALL_D_M, dt)
    return truth, res, dt


def _match(truth_t, est_t, tol):
    """Greedy one-to-one matching of estimated to true contact times."""
    errs, unmatched = [], 0
    used = set()
    for t in truth_t:
        cands = [(abs(e - t), i) for i, e in enumerate(est_t) if i not in used]
        if not cands:
            unmatched += 1
            continue
        err, i = min(cands)
        if err <= tol:
            used.add(i)
            errs.append(err)
        else:
            unmatched += 1
    return np.array(errs), unmatched, len(est_t) - len(used)


SEEDS = range(10)


@pytest.mark.parametrize("rate", RATES)
def test_touch_times_are_sub_frame(rate):
    """Aggregate over 10 random juggles per frame rate (noise 2 % of the ball
    diameter, 10 % dropped detections, 2 gross outliers per track)."""
    errs, missed, extra, total = [], 0, 0, 0
    dt = None
    for seed in SEEDS:
        truth, res, dt = _run(rate, seed=seed)
        interior = truth.contact_t[1:-1]  # first/last contacts have no data on one side
        est = [c.t for c in res.contacts if c.kind == "touch"]
        e, m, x = _match(interior, est, tol=2 * dt)
        errs += list(e)
        missed += m
        extra += x
        total += len(interior)
    errs = np.asarray(errs)
    assert extra == 0, f"{extra} spurious touches at {rate}"
    assert missed <= 0.02 * total, f"missed {missed}/{total} touches at {rate}"
    # Sub-frame: mean error a small fraction of the frame interval, worst case under half a frame.
    assert errs.mean() < 0.1 * dt, (errs.mean(), dt)
    assert errs.max() < 0.5 * dt, (errs.max(), dt)


def test_non_zero_start_time_is_irrelevant():
    _, res0, _ = _run(30.0, seed=7)
    _, res1, _ = _run(30.0, seed=7, t_offset=3600.0 + 0.123)
    t0 = np.array([c.t for c in res0.contacts])
    t1 = np.array([c.t for c in res1.contacts]) - (3600.0 + 0.123)
    assert len(t0) == len(t1)
    np.testing.assert_allclose(t0, t1, atol=1e-6)


def test_low_frame_rate_is_flagged():
    """Low arcs at 10 fps give fewer samples per flight than the pipeline
    requires; this is reported (analysis turns it into a warning)."""
    from juggle_cv.config import PhysicsConfig as PC

    _, res, _ = _run(10.0, seed=1, heights=(0.3, 0.5))
    n_per = [len(s.idx) for s in res.segments if s.kind == "flight"]
    assert not n_per or np.median(n_per) < PC().min_samples_per_flight


def test_frame_rate_invariance():
    """The same juggle sampled at 24, 30, 60 fps and VFR gives the same
    touch times and flight durations to within a few milliseconds."""
    results = {}
    for rate in RATES[1:]:  # 10 fps uses higher arcs, so a different juggle
        truth, res, _ = _run(rate, seed=3, drop=0.05)
        results[rate] = np.array([c.t for c in res.contacts if c.kind == "touch"])
    ref = results[60.0]
    for rate, est in results.items():
        assert len(est) == len(ref), rate
        assert np.max(np.abs(est - ref)) < 0.012, (rate, est - ref)
        assert np.max(np.abs(np.diff(est) - np.diff(ref))) < 0.015


@pytest.mark.parametrize("k", [1.0, 2.0, 2.5, 4.0])
def test_slow_motion_factor_recovered(k):
    truth, res, _ = _run(30.0, g_rel=1 / k**2, seed=4, n=8, noise=0.01)
    assert res.slowmo_k is not None
    assert abs(res.slowmo_k / k - 1) < 0.06, res.slowmo_k


def test_gravity_scale_agreement_for_real_time_footage():
    truth, res, _ = _run(60.0, g_rel=1.0, seed=5, n=8, noise=0.01)
    assert res.g_rel_global == pytest.approx(1.0, rel=0.08)
    assert res.slowmo_consistent


def test_no_touch_while_ball_rests():
    """A ball held still (resting on a foot) produces no touches."""
    from juggle_cv.physics import Track

    t = np.arange(0, 2, 1 / 30)
    rng = np.random.default_rng(0)
    tr = Track(
        t, 400 + rng.normal(0, 1, len(t)), 800 + rng.normal(0, 1, len(t)), np.full(len(t), 80.0), np.arange(len(t))
    )
    res = analyse_track(tr, PhysicsConfig(), BALL_D_M, 1 / 30)
    assert not [c for c in res.contacts if c.kind == "touch"]
    assert all(s.kind != "flight" for s in res.segments)


def test_closest_approach_exact():
    # Two parabolas that cross at t = 1.2345 exactly.
    tc = 1.2345
    fa = Fit(0.0, np.array([10.0, 50.0]), np.array([0.0, -300.0, 400.0]), 0.0)
    pa = fa.pos(tc)
    va = fa.vel(tc)
    # b passes through pa at tc with a different velocity.
    vb = np.array([-30.0, -350.0])
    fb = Fit(tc, np.array([pa[0], vb[0]]), np.array([pa[1], vb[1], 400.0]), 0.0)
    t, d = closest_approach(fa, fb, 1.1, 1.4)
    assert abs(t - tc) < 1e-9 and d < 1e-6
    assert not np.allclose(va, vb)


def test_fit_poly_recovers_coefficients():
    t = np.linspace(0, 1, 25)
    y = 3 + 2 * (t - t.mean()) + 5 * (t - t.mean()) ** 2
    x = 1 + 4 * (t - t.mean())
    f = fit_poly(t, x, y)
    np.testing.assert_allclose(f.cy, [3, 2, 5], atol=1e-9)
    np.testing.assert_allclose(f.cx, [1, 4], atol=1e-9)


def test_robust_diameter_prefers_slow_samples():
    """Blur inflates the apparent diameter at speed; the apex samples win."""
    from juggle_cv.physics import Track

    t = np.linspace(0, 1, 31)
    a = 400.0
    y = 500 - 400 * t + a * t * t  # apex at t = 0.5
    x = np.full_like(t, 300.0)
    speed = np.abs(-400 + 2 * a * t)
    d_true = 80.0
    d_obs = d_true + 0.02 * speed  # blur grows with speed
    tr = Track(t, x, y, d_obs, np.arange(len(t)))
    f = fit_poly(t, x, y)
    d = robust_diameter(tr, np.arange(len(t)), f, 0.4)
    assert abs(d - d_true) / d_true < 0.03
    assert abs(np.median(d_obs) - d_true) / d_true > abs(d - d_true) / d_true


def test_apex_heights_from_ball_scale():
    """End to end through analysis maths: ball-scale apex height matches truth."""
    truth, res, _ = _run(60.0, seed=6, noise=0.01, drop=0.0)
    flights = [s for s in res.segments if s.kind == "flight"]
    starts = {c.after: c for c in res.contacts}
    got = []
    for si, s in enumerate(res.segments):
        if s.kind != "flight" or si not in starts:
            continue
        c = starts[si]
        ta = s.fit.apex_time()
        h_px = s.fit.pos(c.t)[1] - s.fit.pos(ta)[1]
        got.append(h_px / (s.d_px / BALL_D_M))
    # Interior flights correspond to truth heights 1..n-2 (first flight has no start contact).
    exp = truth.apex_heights_m[1:]
    assert len(got) == len(exp), (len(got), len(exp), len(flights))
    np.testing.assert_allclose(got, exp, rtol=0.05, atol=0.01)
