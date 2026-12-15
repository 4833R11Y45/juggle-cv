"""Diagnostic plot of the ball track, fitted segments and contacts.

Requires matplotlib (``pip install -e .[plot]``). Useful for tuning the
physics stage from the cache without re-running the models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import AnalysisResult

KIND_COLOURS = {"flight": "tab:blue", "stall": "tab:orange", "irregular": "tab:red"}


def plot_track(res: AnalysisResult, out_path: str | Path) -> None:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit("`juggle-cv plot` needs matplotlib: pip install -e .[plot]") from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phys = res.physics
    if phys is None:
        return
    tr = phys.track
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1]})
    ax_y, ax_x, ax_d = axes
    ax_y.plot(tr.t, tr.y, ".", color="0.6", ms=4, label="ball centre (stabilised)")
    ax_x.plot(tr.t, tr.x, ".", color="0.6", ms=4)
    ax_d.plot(tr.t, tr.d, ".", color="0.6", ms=4)
    for s in phys.segments:
        ts = np.linspace(tr.t[s.idx[0]], tr.t[s.idx[-1]], 100)
        p = s.fit.pos(ts)
        c = KIND_COLOURS.get(s.kind, "k")
        ax_y.plot(ts, p[:, 1], "-", color=c, lw=1.5)
        ax_x.plot(ts, p[:, 0], "-", color=c, lw=1.5)
        ax_y.plot(tr.t[s.idx], tr.y[s.idx], ".", color=c, ms=5)
        ax_y.text(ts[len(ts) // 2], p[:, 1].min(), f"{s.g_rel:.2f}", fontsize=7, ha="center", va="bottom")
    for tch in res.touches:
        ax_y.axvline(tch.t, color="tab:green" if tch.observed else "tab:olive", lw=0.8, ls="--")
        ax_y.text(tch.t, ax_y.get_ylim()[0], tch.body_part.replace("_", " "), rotation=90, fontsize=7, va="top")
    for c in phys.contacts:
        if c.kind == "landing":
            ax_y.axvline(c.t, color="tab:purple", lw=0.8, ls=":")
    ax_y.invert_yaxis()
    ax_y.set_ylabel("y (px, down)")
    ax_x.set_ylabel("x (px)")
    ax_d.set_ylabel("diameter (px)")
    ax_d.set_xlabel("video time (s, from PTS)")
    ax_y.set_title(f"{Path(res.video).name}: segments (blue flight, orange stall, red irregular); g_rel labels")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
