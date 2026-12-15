"""Build the domain evaluation labels from proposals + an AI agent's review decisions.

Inputs (in ~/football_cv_data/domain_eval): frames_index.json, proposals.json.
Inputs (here): review_decisions.json, condition_tags.json (optional, judged by the AI agent).
Output: training/domain_eval/domain_eval_labels.json  (one record per frame).

Per frame:
  ball: [x1,y1,x2,y2] of the juggled ball or null (no visible ball)
  ball_src: proposal | hand | roi_propose
  ignore: list of boxes (ambiguous balls, spare floor balls)
  person: main person box (largest COCO YOLOX-L person proposal, checked on
          the overview sheets; not tightened by hand)
  edge: ball box touches the image border (computed)
  small: ball diameter < 32 px at the 640 detector input (computed)
  blurred / occluded: judged by the AI agent (condition_tags.json)
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "football_cv_data/domain_eval"


def main() -> None:
    index = json.loads((DATA / "frames_index.json").read_text())
    P = json.loads((DATA / "proposals.json").read_text())
    R = json.loads((HERE / "review_decisions.json").read_text())
    T = json.loads((HERE / "condition_tags.json").read_text()) if (HERE / "condition_tags.json").exists() else {}
    none = set(R["none"])
    st = R["ignore_static_balls"]
    out = []
    stats = {"frames": 0, "ball": 0, "none": 0, "accepted_proposal": 0, "added_or_replaced": 0,
             "changed_choice": 0, "ignored_ambiguous": 0}
    for i, it in enumerate(index):
        f = it["file"]
        p = P[f]
        W, H = it["width"], it["height"]
        rec = {"id": i, "file": f, "clip": it["clip"], "group": it["group"], "frame": it["frame"],
               "width": W, "height": H, "ball": None, "ball_src": None, "ignore": [], "person": None}
        k = str(i)
        if k in R["box"]:
            rec["ball"], rec["ball_src"] = R["box"][k]["box"], "hand/roi"
            stats["added_or_replaced"] += 1
        elif k in R["none_but_ignore"]:
            rec["ignore"] += R["none_but_ignore"][k]
            stats["ignored_ambiguous"] += 1
        elif i in none:
            pass
        else:
            j = R["choose"].get(k, 0)
            if j:
                stats["changed_choice"] += 1
            rec["ball"] = p["ball"][j]["box"]
            rec["ball_src"] = "proposal"
            stats["accepted_proposal"] += 1
        if "43511" in it["clip"]:
            rec["ignore"].append(st["clip_43511_all_frames"])
        for j in st["43513_from_proposals"].get(k, []):
            rec["ignore"].append(p["ball"][j]["box"])
        if p["person"]:
            rec["person"] = max((c["box"] for c in p["person"]), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        if rec["ball"] is not None:
            b = [max(0.0, rec["ball"][0]), max(0.0, rec["ball"][1]), min(W, rec["ball"][2]), min(H, rec["ball"][3])]
            rec["ball"] = [round(v, 1) for v in b]
            w, h = b[2] - b[0], b[3] - b[1]
            tol = 0.02 * max(w, h)
            cx = b[0] <= tol or b[2] >= W - tol
            cy = b[1] <= tol or b[3] >= H - tol
            rec["edge"] = bool(cx or cy)
            d = h if (cx and not cy) else w if (cy and not cx) else min(w, h)
            rec["diam_label"] = None if (cx and cy) else round(d, 1)
            rec["small"] = bool(min(w, h) * 640 / max(W, H) < 32) if not rec["edge"] else bool(d * 640 / max(W, H) < 32)
            rec["blurred"] = k in T.get("blurred", [])
            rec["occluded"] = k in T.get("occluded", [])
            stats["ball"] += 1
        else:
            stats["none"] += 1
        stats["frames"] += 1
        out.append(rec)
    (HERE / "domain_eval_labels.json").write_text(json.dumps({"stats": stats, "frames": out}, indent=0))
    print(stats)


if __name__ == "__main__":
    main()
