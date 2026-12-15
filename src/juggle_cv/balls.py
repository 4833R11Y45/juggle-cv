"""Ball size: the metric reference for every height and scale.

The pipeline never needs the registry file: the built-in default is a size 5
ball as specified by the FIFA Quality Programme for Footballs testing manual
(February 2018, requirements table, outdoor size 5): circumference
68.0-70.0 cm across the quality marks (68.5-69.5 cm for the tightest mark).
Diameter = circumference / pi. The nominal value uses 69.0 cm; the uncertainty
spans the full 68.0-70.0 cm range (about +-1.4 %).

https://digitalhub.fifa.com/m/4e93a32cd03542cf/original/testing-manual-fifa-quality-programme-for-footballs-2018.pdf

A different ball can be chosen by name from ``configs/balls.yaml`` or given
directly as a diameter. Nothing is inferred from the video file name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

FIFA_SIZE5_CIRCUMFERENCE_M = (0.680, 0.690, 0.700)  # min, nominal, max
FIFA_MANUAL_URL = (
    "https://digitalhub.fifa.com/m/4e93a32cd03542cf/original/"
    "testing-manual-fifa-quality-programme-for-footballs-2018.pdf"
)


@dataclass(frozen=True)
class BallSpec:
    name: str
    diameter_m: float
    diameter_min_m: float
    diameter_max_m: float
    note: str = ""

    @property
    def radius_m(self) -> float:
        return self.diameter_m / 2.0

    @property
    def rel_uncertainty(self) -> float:
        """Half-width of the permitted diameter range relative to nominal."""
        return (self.diameter_max_m - self.diameter_min_m) / (2.0 * self.diameter_m)

    @classmethod
    def from_diameter(cls, diameter_m: float, rel_uncertainty: float = 0.0) -> BallSpec:
        return cls(
            name="custom",
            diameter_m=diameter_m,
            diameter_min_m=diameter_m * (1 - rel_uncertainty),
            diameter_max_m=diameter_m * (1 + rel_uncertainty),
            note="user-supplied diameter",
        )


def default_ball() -> BallSpec:
    cmin, cnom, cmax = FIFA_SIZE5_CIRCUMFERENCE_M
    return BallSpec(
        "size5",
        cnom / math.pi,
        cmin / math.pi,
        cmax / math.pi,
        "default: FIFA Quality Programme size 5 (assumed, not measured from the video)",
    )


def _spec_from_entry(name: str, entry: dict) -> BallSpec:
    note = str(entry.get("description", ""))
    if "circumference_m" in entry:
        c = float(entry["circumference_m"])
        cmin = float(entry.get("circumference_min_m", c))
        cmax = float(entry.get("circumference_max_m", c))
        return BallSpec(name, c / math.pi, cmin / math.pi, cmax / math.pi, note)
    d = float(entry["diameter_m"])
    return BallSpec(name, d, float(entry.get("diameter_min_m", d)), float(entry.get("diameter_max_m", d)), note)


def resolve_ball(name: str | None = None, registry_path: str | Path | None = None) -> BallSpec:
    """Ball by registry name; the built-in size 5 default when name is None."""
    if name is None or name == "size5" and not (registry_path and Path(registry_path).exists()):
        return default_ball()
    if registry_path is None or not Path(registry_path).exists():
        raise FileNotFoundError(f"ball '{name}' requested but registry {registry_path} not found")
    with open(registry_path, encoding="utf-8") as fh:
        reg = yaml.safe_load(fh) or {}
    balls = reg.get("balls", {})
    if name not in balls:
        raise KeyError(f"ball '{name}' not in {registry_path}; available: {sorted(balls)}")
    return _spec_from_entry(name, balls[name])
