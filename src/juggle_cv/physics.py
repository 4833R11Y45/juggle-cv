"""Stage 2: ballistic segmentation of the ball track and physical quantities.

Model
-----
Between contacts the ball is in free flight. In stabilised image coordinates
(camera motion removed, y pointing down) its centre follows

    x(t) = x0 + vx * (t - t0)
    y(t) = y0 + vy * (t - t0) + a * (t - t0)^2,     a = g_app / 2 > 0

where t is the presentation timestamp of each frame in seconds (video time)
and g_app is the apparent gravity in px/s^2. If the clip is slow motion by a
factor k (k seconds of video per real second), g_app = g * px_per_m / k^2.

The track is cut into segments that each fit this model (``flight``) or that
are nearly static/supported (``stall``: ball resting on the foot, neck or the
ground). A contact is the boundary between two consecutive segments and its
time is where the two fitted curves meet, which is not tied to the frame grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import PhysicsConfig

G = 9.81  # m/s^2, standard gravity

# Fit-quality heuristics (dimensionless). Residual thresholds themselves are
# in PhysicsConfig, in ball diameters.
# Placeholder interval when a track has fewer than two samples: nothing can be
# fitted then, so the value never reaches any output.
NO_SAMPLES_DT_S = 1 / 30
DEFAULT_NOISE_DIAMETERS = 0.05  # assumed 1-sigma detector centre noise
RMS_FRACTION_OF_TOL = 0.5  # a segment's RMS residual must stay below this x tolerance
MAX_UPWARD_GRAVITY_REL = 0.2  # tolerated negative curvature (noise) relative to g at ball scale
SEED_GRAVITY_HEADROOM = 1.5  # seeds may curve this much more than max_rel_gravity
MERGE_MAX_RESIDUAL_FACTOR = 1.5  # worst point of a merged segment, x merge tolerance
GRAVITY_PRIOR_REL_SIGMA = 0.3  # relative std of the gravity prior in pass 2
FLIGHT_GRAVITY_BAND = (0.4, 2.0)  # flights must lie within this factor of the clip median
OBSERVED_GAP_FRAMES = 2.5  # a contact with a data gap below this many sampling intervals is "observed"


# --------------------------------------------------------------------------- #
# Track container and polynomial model
# --------------------------------------------------------------------------- #
@dataclass
class Track:
    """Ball observations in stabilised coordinates (one row per detection)."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    d: np.ndarray  # apparent diameter, px (stabilised)
    frame: np.ndarray  # source frame index
    speed_dir: np.ndarray | None = None  # unused placeholder for extensions

    def __len__(self) -> int:
        return len(self.t)

    def subset(self, idx: np.ndarray) -> Track:
        return Track(self.t[idx], self.x[idx], self.y[idx], self.d[idx], self.frame[idx])


@dataclass
class Fit:
    t0: float
    cx: np.ndarray  # (2,) x = cx0 + cx1*tau
    cy: np.ndarray  # (3,) y = cy0 + cy1*tau + cy2*tau^2
    rms: float

    @property
    def a(self) -> float:
        return float(self.cy[2])

    @property
    def g_px(self) -> float:
        """Apparent downward acceleration in px/s^2 (video time)."""
        return 2.0 * float(self.cy[2])

    def pos(self, t: np.ndarray | float) -> np.ndarray:
        tau = np.asarray(t, float) - self.t0
        return np.stack([self.cx[0] + self.cx[1] * tau, self.cy[0] + self.cy[1] * tau + self.cy[2] * tau**2], -1)

    def vel(self, t: np.ndarray | float) -> np.ndarray:
        tau = np.asarray(t, float) - self.t0
        return np.stack([np.full_like(tau, self.cx[1]), self.cy[1] + 2 * self.cy[2] * tau], -1)

    def apex_time(self) -> float | None:
        if self.cy[2] <= 0:
            return None
        return self.t0 - self.cy[1] / (2 * self.cy[2])


def fit_poly(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | float = 1.0,
    a_prior: float | None = None,
    a_prior_sigma: float | None = None,
) -> Fit:
    """Weighted least squares: x linear, y quadratic, optional Gaussian prior on a."""
    t = np.asarray(t, float)
    t0 = float(t.mean())
    tau = t - t0
    w = 1.0 / np.broadcast_to(np.asarray(sigma, float), t.shape)
    Ax = np.stack([np.ones_like(tau), tau], 1) * w[:, None]
    cx = np.linalg.lstsq(Ax, x * w, rcond=None)[0]
    Ay = np.stack([np.ones_like(tau), tau, tau**2], 1) * w[:, None]
    by = y * w
    if a_prior is not None and a_prior_sigma:
        Ay = np.vstack([Ay, [0, 0, 1.0 / a_prior_sigma]])
        by = np.append(by, a_prior / a_prior_sigma)
    cy = np.linalg.lstsq(Ay, by, rcond=None)[0]
    f = Fit(t0, cx, cy, 0.0)
    r = residuals(f, t, x, y)
    f.rms = float(np.sqrt(np.mean(r**2))) if len(r) else 0.0
    return f


def residuals(f: Fit, t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = f.pos(t)
    return np.hypot(p[..., 0] - x, p[..., 1] - y)


def closest_approach(fa: Fit, fb: Fit, t_lo: float, t_hi: float) -> tuple[float, float]:
    """Time in [t_lo, t_hi] where curves a and b are closest, and that distance.

    The squared distance is a quartic in t; its stationary points are the real
    roots of a cubic, so this is exact rather than grid-limited.
    """
    ref = 0.5 * (t_lo + t_hi)

    def coeffs(f: Fit) -> tuple[np.ndarray, np.ndarray]:
        s = ref - f.t0  # re-express around ref: tau_f = tau + s
        px = np.array([f.cx[0] + f.cx[1] * s, f.cx[1], 0.0])
        py = np.array([f.cy[0] + f.cy[1] * s + f.cy[2] * s * s, f.cy[1] + 2 * f.cy[2] * s, f.cy[2]])
        return px, py

    ax, ay = coeffs(fa)
    bx, by = coeffs(fb)
    dx, dy = ax - bx, ay - by  # ascending powers

    # D = dx^2 + dy^2; D' = 2 (dx dx' + dy dy')
    def mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.convolve(p, q)

    ddx = np.array([dx[1], 2 * dx[2]])
    ddy = np.array([dy[1], 2 * dy[2]])
    deriv = np.zeros(5)
    m1, m2 = mul(dx, ddx), mul(dy, ddy)
    deriv[: len(m1)] += m1
    deriv[: len(m2)] += m2
    deriv = np.trim_zeros(deriv, "b")
    cands = [t_lo - ref, t_hi - ref]
    if len(deriv) > 1:
        for r in np.roots(deriv[::-1]):
            if abs(r.imag) < 1e-9 and t_lo - ref <= r.real <= t_hi - ref:
                cands.append(float(r.real))
    best_t, best_d = 0.0, np.inf
    for c in cands:
        d = np.hypot(np.polyval(dx[::-1], c), np.polyval(dy[::-1], c))
        if d < best_d:
            best_t, best_d = c, float(d)
    return best_t + ref, best_d


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    idx: np.ndarray  # indices into the Track
    fit: Fit
    kind: str = "flight"  # flight | stall
    d_px: float = 0.0  # robust apparent ball diameter for this segment
    g_rel: float = float("nan")  # g_app / (9.81 * px_per_m) = 1 / k^2

    @property
    def t_first(self) -> float:
        return float(self._t[self.idx[0]])

    @property
    def t_last(self) -> float:
        return float(self._t[self.idx[-1]])

    _t: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]


def _gprior(d: float, ball_d_m: float, g_rel: float | None) -> tuple[float | None, float | None]:
    if g_rel is None:
        return None, None
    a = 0.5 * g_rel * G * d / ball_d_m
    return a, GRAVITY_PRIOR_REL_SIGMA * a


def _fit_idx(tr: Track, idx: np.ndarray, noise: float, ball_d_m: float, g_rel: float | None) -> Fit:
    d = float(np.median(tr.d[idx]))
    ap, aps = _gprior(d, ball_d_m, g_rel)
    return fit_poly(tr.t[idx], tr.x[idx], tr.y[idx], noise * d, ap, aps)


@dataclass(frozen=True)
class SampleCounts:
    """Sample-count limits derived from the observed frame interval."""

    seed: int
    min_arc: int
    outlier_run: int
    refine: int

    @classmethod
    def from_dt(cls, cfg: PhysicsConfig, frame_dt: float) -> SampleCounts:
        dt = max(frame_dt, 1e-4)
        seed = max(cfg.seed_points, int(np.ceil(cfg.seed_min_duration_s / dt)) + 1)
        return cls(
            seed=seed,
            min_arc=max(cfg.min_arc_points, seed + 1),
            outlier_run=max(1, int(round(cfg.max_outlier_run_s / dt))),
            refine=max(3, int(round(cfg.refine_window_s / dt))),
        )


def segment_track(
    tr: Track,
    cfg: PhysicsConfig,
    ball_d_m: float,
    g_rel: float | None = None,
    noise: float = DEFAULT_NOISE_DIAMETERS,
    counts: SampleCounts | None = None,
) -> list[np.ndarray]:
    """Greedy robust growth of polynomial segments.

    A segment is seeded on ``seed_points`` consecutive observations that fit
    the model, then grown forward one observation at a time while the next
    observation lies within ``inlier_tol`` ball diameters of the prediction.
    Misfits spanning up to ``max_outlier_run_s`` are skipped (blurred or
    wrong detections); a longer run ends the segment.
    """
    counts = counts or SampleCounts.from_dt(cfg, float(np.median(np.diff(tr.t))) if len(tr) > 1 else NO_SAMPLES_DT_S)
    n = len(tr)
    segs: list[np.ndarray] = []
    i = 0

    def seed_ok(seed: np.ndarray) -> Fit | None:
        if np.any(np.diff(tr.t[seed]) > cfg.max_gap_s):
            return None
        f = _fit_idx(tr, seed, noise, ball_d_m, g_rel)
        d = float(np.median(tr.d[seed]))
        g_ball = G * d / ball_d_m
        if (
            f.rms > RMS_FRACTION_OF_TOL * cfg.inlier_tol_diameters * d
            or f.g_px < -MAX_UPWARD_GRAVITY_REL * g_ball
            or f.g_px > cfg.max_rel_gravity * g_ball * SEED_GRAVITY_HEADROOM
        ):
            return None
        return f

    while i <= n - counts.min_arc:
        seed = np.arange(i, i + counts.seed)
        f = seed_ok(seed)
        if f is None and i + counts.seed < n:
            # Tolerate one bad detection inside the seed window (it starts at i).
            window = np.arange(i, i + counts.seed + 1)
            for k in range(1, len(window)):
                cand = np.delete(window, k)
                f = seed_ok(cand)
                if f is not None:
                    seed = cand
                    break
        if f is None:
            i += 1
            continue
        members = list(seed)
        misses = 0
        j = seed[-1] + 1
        while j < n:
            if tr.t[j] - tr.t[members[-1]] > cfg.max_gap_s:
                break
            dj = max(float(np.median(tr.d[members[-counts.seed :]])), 1.0)
            r = float(residuals(f, tr.t[j : j + 1], tr.x[j : j + 1], tr.y[j : j + 1])[0])
            if r <= cfg.inlier_tol_diameters * dj:
                trial = np.array(members + [j])
                f2 = _fit_idx(tr, trial, noise, ball_d_m, g_rel)
                # Accept only if the refit still explains the segment.
                if f2.rms <= RMS_FRACTION_OF_TOL * cfg.inlier_tol_diameters * dj:
                    members.append(j)
                    f = f2
                    misses = 0
                    j += 1
                    continue
            misses += 1
            if misses > counts.outlier_run:
                break
            j += 1
        if len(members) >= counts.min_arc:
            segs.append(np.array(members))
            i = members[-1] + 1
        else:
            i += 1
    return segs


def robust_fit(
    tr: Track, idx: np.ndarray, cfg: PhysicsConfig, noise: float, ball_d_m: float, g_rel: float | None
) -> tuple[Fit, np.ndarray]:
    """Fit, then repeatedly drop the single worst observation while any
    residual exceeds the inlier tolerance. Removing one point at a time keeps
    a gross outlier from dragging the fit and evicting good points with it."""
    keep = np.asarray(idx)
    d = float(np.median(tr.d[keep]))
    tol = cfg.inlier_tol_diameters * d
    f = _fit_idx(tr, keep, noise, ball_d_m, g_rel)
    while len(keep) > cfg.seed_points:
        r = residuals(f, tr.t[keep], tr.x[keep], tr.y[keep])
        worst = int(np.argmax(r))
        if r[worst] <= tol:
            break
        keep = np.delete(keep, worst)
        f = _fit_idx(tr, keep, noise, ball_d_m, g_rel)
    return f, keep


def _truncated_cost(
    tr: Track, idx: np.ndarray, cfg: PhysicsConfig, noise: float, ball_d_m: float, g_rel: float | None
) -> tuple[float, np.ndarray]:
    f, keep = robust_fit(tr, idx, cfg, noise, ball_d_m, g_rel)
    d = float(np.median(tr.d[idx]))
    r = residuals(f, tr.t[idx], tr.x[idx], tr.y[idx]) / (cfg.inlier_tol_diameters * d)
    return float(np.sum(np.minimum(r, 1.0) ** 2)), keep


def refine_boundaries(
    tr: Track,
    segs: list[np.ndarray],
    cfg: PhysicsConfig,
    ball_d_m: float,
    g_rel: float | None,
    noise: float = DEFAULT_NOISE_DIAMETERS,
    counts: SampleCounts | None = None,
) -> list[np.ndarray]:
    """Re-split the observations around each boundary.

    Greedy growth tends to hand the first point after a contact to the earlier
    segment, and seed windows that straddle a contact leave junction points
    unassigned. The members of two neighbouring segments plus any skipped
    observations between them are pooled and re-split at the position that
    minimises a truncated squared residual (outliers cost a constant, so a
    single bad detection cannot move the split). Outliers of the final fits
    are dropped.
    """
    counts = counts or SampleCounts.from_dt(cfg, float(np.median(np.diff(tr.t))) if len(tr) > 1 else NO_SAMPLES_DT_S)
    segs = [s.copy() for s in segs]
    for k in range(len(segs) - 1):
        a, b = segs[k], segs[k + 1]
        if tr.t[b[0]] - tr.t[a[-1]] > cfg.max_gap_s:
            continue
        pool = np.concatenate([a, np.arange(a[-1] + 1, b[0]), b])
        n_gap = b[0] - a[-1] - 1
        best = None
        lo = max(cfg.seed_points, len(a) - counts.refine)
        hi = min(len(pool) - cfg.seed_points, len(a) + n_gap + counts.refine)
        for na in range(lo, hi + 1):
            ca, ka = _truncated_cost(tr, pool[:na], cfg, noise, ball_d_m, g_rel)
            cb, kb = _truncated_cost(tr, pool[na:], cfg, noise, ball_d_m, g_rel)
            if best is None or ca + cb < best[0]:
                best = (ca + cb, ka, kb)
        if best is not None:
            segs[k], segs[k + 1] = best[1], best[2]
    return segs


def merge_segments(
    tr: Track,
    segs: list[np.ndarray],
    cfg: PhysicsConfig,
    ball_d_m: float,
    g_rel: float | None,
    noise: float = DEFAULT_NOISE_DIAMETERS,
) -> list[np.ndarray]:
    """Merge neighbours that are one continuous trajectory (occlusion gaps,
    the ball leaving the frame and coming back without being touched)."""
    out = [segs[0]] if segs else []
    for s in segs[1:]:
        prev = out[-1]
        joined = np.concatenate([prev, s])
        f = _fit_idx(tr, joined, noise, ball_d_m, g_rel)
        d = float(np.median(tr.d[joined]))
        r = residuals(f, tr.t[joined], tr.x[joined], tr.y[joined])
        g_ball = G * d / ball_d_m
        if (
            np.max(r) <= cfg.merge_tol_diameters * d * MERGE_MAX_RESIDUAL_FACTOR
            and np.sqrt(np.mean(r**2)) <= RMS_FRACTION_OF_TOL * cfg.merge_tol_diameters * d
            and f.g_px >= -MAX_UPWARD_GRAVITY_REL * g_ball
        ):
            out[-1] = joined
        else:
            out.append(s)
    return out


# --------------------------------------------------------------------------- #
# Scale
# --------------------------------------------------------------------------- #
def robust_diameter(tr: Track, idx: np.ndarray, fit: Fit, apex_fraction: float) -> float:
    """Median apparent diameter over the slowest samples of a segment.

    Motion blur stretches the detector box along the direction of travel; the
    track stores min(w, h), and taking the slowest fraction of the segment
    (around the apex) further limits blur.
    """
    sp = np.hypot(*fit.vel(tr.t[idx]).T)
    k = max(3, int(np.ceil(apex_fraction * len(idx))))
    sel = idx[np.argsort(sp)[:k]]
    return float(np.median(tr.d[sel]))


# --------------------------------------------------------------------------- #
# Full analysis
# --------------------------------------------------------------------------- #
@dataclass
class Contact:
    t: float  # contact time, video seconds (sub-frame)
    t_sigma: float  # 1-sigma timing uncertainty, s
    x: float  # stabilised position of the ball centre at contact
    y: float
    d_px: float  # apparent ball diameter at contact (stabilised px)
    before: int | None  # segment index before (None at clip start)
    after: int | None
    kind: str  # touch | launch | landing
    observed: bool  # ball visible around the contact
    meet_dist_d: float  # how close the two fitted curves meet, in diameters
    extrap_d: float = 0.0  # distance from the contact to the nearest observed sample, diameters


@dataclass
class PhysicsResult:
    track: Track
    segments: list[Segment]
    contacts: list[Contact]
    g_rel_global: float | None  # median 1/k^2 over flights
    g_rel_spread: float | None  # relative IQR/2
    slowmo_k: float | None
    slowmo_consistent: bool
    notes: list[str]


def _classify(
    tr: Track, segs: list[np.ndarray], cfg: PhysicsConfig, ball_d_m: float, g_rel: float | None, noise: float
) -> list[Segment]:
    out = []
    for idx in segs:
        f = _fit_idx(tr, idx, noise, ball_d_m, g_rel)
        d = robust_diameter(tr, idx, f, cfg.apex_fraction)
        g_ball = G * d / ball_d_m
        # Without prior: free fit for the gravity estimate.
        ff = _fit_idx(tr, idx, noise, ball_d_m, None) if g_rel is not None else f
        seg = Segment(idx=idx, fit=f, d_px=d, g_rel=ff.g_px / g_ball)
        seg._t = tr.t
        sp = np.hypot(*f.vel(tr.t[idx]).T) / d
        span = tr.t[idx[-1]] - tr.t[idx[0]]
        if np.median(sp) < cfg.stall_speed_diameters_per_s and span >= cfg.stall_min_duration_s:
            seg.kind = "stall"
        out.append(seg)
    return out


def global_gravity(segments: list[Segment], cfg: PhysicsConfig) -> tuple[float | None, float | None]:
    vals, wts = [], []
    for s in segments:
        if s.kind != "flight" or len(s.idx) < 8:
            continue
        if cfg.min_rel_gravity <= s.g_rel <= cfg.max_rel_gravity:
            vals.append(s.g_rel)
            wts.append(len(s.idx))
    if len(vals) < 2:
        return None, None
    v = np.asarray(vals)
    med = float(np.median(v))
    q1, q3 = np.percentile(v, [25, 75])
    return med, float((q3 - q1) / 2 / med)


def trim_isolated_ends(
    tr: Track,
    segs: list[np.ndarray],
    cfg: PhysicsConfig,
    counts: SampleCounts,
    noise: float,
    ball_d_m: float,
    g_rel: float | None,
) -> list[np.ndarray]:
    """Drop small end groups that the rest of the segment does not predict.

    A parabola fitted through a long run plus a few samples far away in time
    passes through those samples almost exactly (extrapolation leverage), so
    the in-sample residual test cannot reject them. A false detection after
    the ball has left the frame then bends the arc and moves the contact.
    Each small end group cut off by a gap is therefore checked against a fit
    made without it (a leave-group-out prediction test).
    """
    out = []
    for idx in segs:
        idx = np.asarray(idx)
        changed = True
        while changed and len(idx) > counts.min_arc:
            changed = False
            gaps = np.diff(tr.t[idx])
            # More frames missing in a row than an outlier run may span.
            breaks = np.flatnonzero(gaps > (counts.outlier_run + 1.5) * float(np.median(gaps)))
            if len(breaks) == 0:
                break
            head, tail = breaks[0] + 1, len(idx) - breaks[-1] - 1
            for group, rest in ((idx[:head], idx[head:]), (idx[len(idx) - tail :], idx[: len(idx) - tail])):
                if len(group) >= counts.seed or len(rest) < counts.min_arc:
                    continue
                f = _fit_idx(tr, rest, noise, ball_d_m, g_rel)
                tol = cfg.inlier_tol_diameters * float(np.median(tr.d[rest]))
                if np.max(residuals(f, tr.t[group], tr.x[group], tr.y[group])) > tol:
                    idx, changed = rest, True
                    break
        out.append(idx)
    return out


def analyse_track(
    tr: Track, cfg: PhysicsConfig, ball_d_m: float, frame_dt: float, noise: float = DEFAULT_NOISE_DIAMETERS
) -> PhysicsResult:
    notes: list[str] = []
    counts = SampleCounts.from_dt(cfg, frame_dt)
    if len(tr) < counts.min_arc:
        return PhysicsResult(tr, [], [], None, None, None, False, ["too few ball observations"])
    # Pass 1: free fits -> global apparent gravity.
    segs = segment_track(tr, cfg, ball_d_m, None, noise, counts)
    segs = refine_boundaries(tr, segs, cfg, ball_d_m, None, noise, counts)
    segs = merge_segments(tr, segs, cfg, ball_d_m, None, noise)
    segs = trim_isolated_ends(tr, segs, cfg, counts, noise, ball_d_m, None)
    seg_objs = _classify(tr, segs, cfg, ball_d_m, None, noise)
    g_rel, spread = global_gravity(seg_objs, cfg)
    # Pass 2: gravity prior from pass 1 stabilises short arcs.
    if g_rel is not None:
        segs = segment_track(tr, cfg, ball_d_m, g_rel, noise, counts)
        segs = refine_boundaries(tr, segs, cfg, ball_d_m, g_rel, noise, counts)
        segs = merge_segments(tr, segs, cfg, ball_d_m, g_rel, noise)
        segs = trim_isolated_ends(tr, segs, cfg, counts, noise, ball_d_m, g_rel)
        seg_objs = _classify(tr, segs, cfg, ball_d_m, g_rel, noise)
        g2, s2 = global_gravity(seg_objs, cfg)
        if g2 is not None:
            g_rel, spread = g2, s2
    else:
        notes.append("not enough clean flights to estimate apparent gravity")

    # Flights must have plausible gravity; otherwise they are not ballistic.
    in_band = [s for s in seg_objs if s.kind == "flight" and _gravity_ok(s, cfg, g_rel)]
    typical_rms = float(np.median([s.fit.rms / s.d_px for s in in_band])) if in_band else None
    for s in seg_objs:
        if s.kind == "flight" and not _gravity_ok(s, cfg, g_rel):
            # A short, fast arc has a poorly determined free-fit curvature:
            # keep it as a flight when the gravity-constrained fit (s.fit)
            # explains it about as well as the clip's ordinary flights.
            # Otherwise low curvature means a supported ball (stall), and
            # anything else is unknown motion.
            speed = float(np.median(np.hypot(*s.fit.vel(tr.t[s.idx]).T)) / s.d_px)
            if (
                typical_rms is not None
                and speed >= cfg.stall_speed_diameters_per_s
                and s.fit.rms / s.d_px <= cfg.short_arc_rms_factor * typical_rms
            ):
                continue
            lo = cfg.min_rel_gravity if g_rel is None else FLIGHT_GRAVITY_BAND[0] * g_rel
            s.kind = "stall" if s.g_rel < lo else "irregular"

    contacts = find_contacts(tr, seg_objs, cfg, frame_dt, noise)
    k = None
    consistent = False
    if g_rel is not None and g_rel > 0:
        k = float(1.0 / np.sqrt(g_rel))
        consistent = spread is not None and spread <= cfg.slowmo_consistency_tol
    return PhysicsResult(tr, seg_objs, contacts, g_rel, spread, k, consistent, notes)


def _gravity_ok(s: Segment, cfg: PhysicsConfig, g_rel: float | None) -> bool:
    lo = cfg.min_rel_gravity if g_rel is None else FLIGHT_GRAVITY_BAND[0] * g_rel
    hi = (
        cfg.max_rel_gravity
        if g_rel is None
        else min(FLIGHT_GRAVITY_BAND[1] * g_rel, cfg.max_rel_gravity * SEED_GRAVITY_HEADROOM)
    )
    return lo <= s.g_rel <= hi


def find_contacts(tr: Track, segs: list[Segment], cfg: PhysicsConfig, frame_dt: float, noise: float) -> list[Contact]:
    contacts: list[Contact] = []
    margin = max(cfg.touch_search_margin_s, frame_dt)
    for k in range(len(segs) - 1):
        a, b = segs[k], segs[k + 1]
        if a.kind == "irregular" or b.kind == "irregular":
            continue
        if a.kind == "stall" and b.kind == "stall":
            continue
        gap = b.t_first - a.t_last
        lo, hi = a.t_last - margin, b.t_first + margin
        t_c, dist = closest_approach(a.fit, b.fit, lo, hi)
        d = 0.5 * (a.d_px + b.d_px)
        rel_v = np.hypot(*(a.fit.vel(t_c) - b.fit.vel(t_c)))
        sigma_t = float(noise * d / max(rel_v, 1e-6))
        sigma_t = float(min(sigma_t, max(gap, frame_dt)))
        observed = gap <= OBSERVED_GAP_FRAMES * frame_dt
        if gap > cfg.max_touch_gap_s:
            continue  # unobserved: do not invent a contact
        if dist > cfg.touch_meet_tol_diameters * d:
            # Curves never meet: probably more than one unseen contact. Keep
            # a contact at the closest approach but mark it unobserved.
            observed = False
        if a.kind == "flight" and b.kind == "flight":
            kind = "touch"
        elif a.kind == "stall":
            kind = "launch"
        else:
            kind = "landing"
        if kind != "touch" and dist > cfg.touch_meet_tol_diameters * d:
            # A flight that ends in a stall (trap, sole stop) or starts from one
            # without the curves meeting: the ball left ballistic motion where
            # the flight's observations end (or begin), not at the closest
            # approach of two curves that never touch.
            t_c = a.t_last if kind == "landing" else b.t_first
            fl = a if kind == "landing" else b
            p = fl.fit.pos(t_c)
        else:
            p = 0.5 * (a.fit.pos(t_c) + b.fit.pos(t_c))
        seen = np.array([[tr.x[a.idx[-1]], tr.y[a.idx[-1]]], [tr.x[b.idx[0]], tr.y[b.idx[0]]]])
        extrap = float(np.min(np.hypot(*(seen - p).T))) / d
        contacts.append(Contact(t_c, sigma_t, float(p[0]), float(p[1]), d, k, k + 1, kind, observed, dist / d, extrap))
    return contacts
