"""JSON / CSV export of an analysis."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, fields
from pathlib import Path

from .analysis import AnalysisResult, Flight, TouchEvent


def write_reports(res: AnalysisResult, out_dir: str | Path, extra: dict | None = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = res.to_dict()
    if extra:
        data.update(extra)
    paths = {"json": out / "analysis.json", "touches_csv": out / "touches.csv", "flights_csv": out / "flights.csv"}
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    for key, rows, cls in (("touches_csv", res.touches, TouchEvent), ("flights_csv", res.flights, Flight)):
        with open(paths[key], "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=[f.name for f in fields(cls)])
            w.writeheader()
            for r in rows:
                w.writerow(asdict(r))
    return paths
