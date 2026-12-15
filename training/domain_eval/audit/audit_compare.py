"""Compare an AI agent's blind readings of ball extent with the evaluation labels and
with each detector's matched boxes (label-bias audit). Regenerates the crop
geometry of the audit tiles with the same seed as the sheet generator."""
import json
import random
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
L = [r for r in json.load(open(H.parent / "domain_eval_labels.json"))["frames"] if r["ball"] and not r["occluded"] and not r["edge"]]
rng = random.Random(1); sel = []
for bl in (True, False):
    pool = [r for r in L if r["blurred"] == bl]; rng.shuffle(pool)
    byclip = {}
    for r in pool: byclip.setdefault(r["clip"], []).append(r)
    out = []; k = 0
    while len(out) < 24:
        for c in sorted(byclip):
            if k < len(byclip[c]) and len(out) < 24: out.append(byclip[c][k])
        k += 1
    sel += out
Z = 400; read = json.load(open(H / "hand_readings.json")); rows = []
for n, r in enumerate(sel):
    b = r["ball"]; cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; s = 1.45*max(b[2]-b[0], b[3]-b[1])
    cx += rng.uniform(-0.1, 0.1)*s; cy += rng.uniform(-0.1, 0.1)*s
    x0, y0, k = cx-s/2, cy-s/2, Z/s
    q = read[str(n)]; hb = [x0+q[0]/k, y0+q[1]/k, x0+q[2]/k, y0+q[3]/k]
    rows.append({"id": r["id"], "blurred": r["blurred"], "hand": hb, "label": b,
                 "d_hand": min(hb[2]-hb[0], hb[3]-hb[1]), "d_label": min(b[2]-b[0], b[3]-b[1])})
res = {}
for name, f in [("label", lambda r: r["d_label"])]:
    for g, fil in (("all", lambda r: True), ("blurred", lambda r: r["blurred"]), ("sharp", lambda r: not r["blurred"])):
        e = np.array([f(r)/r["d_hand"]-1 for r in rows if fil(r)])
        res[f"{name}_vs_hand_{g}"] = {"n": len(e), "mean": float(e.mean()), "median": float(np.median(e)), "std": float(e.std())}
sys.path.insert(0, str(H.parents[1]))
from common.metrics import iou

for dn in sys.argv[1:]:
    D = json.load(open(H.parents[1] / "results/domain" / f"{dn}_dets.json"))
    for g, fil in (("all", lambda r: True), ("blurred", lambda r: r["blurred"]), ("sharp", lambda r: not r["blurred"])):
        e = []
        for r in rows:
            if not fil(r): continue
            d = D[str(r["id"])]["ball"]
            if not d: continue
            bx = np.array([x[:4] for x in d]); sc = np.array([x[4] for x in d])
            ii = iou(bx, np.array([r["hand"]]))[:, 0]; ok = (ii >= 0.5) & (sc >= 0.15)
            if ok.any():
                j = int(np.argmax(np.where(ok, sc, -1))); e.append(min(bx[j][2]-bx[j][0], bx[j][3]-bx[j][1])/r["d_hand"]-1)
        e = np.array(e)
        res[f"{dn}_vs_hand_{g}"] = {"n": len(e), "mean": float(e.mean()), "median": float(np.median(e)), "std": float(e.std())}
json.dump({"rows": rows, "summary": res}, open(H / "audit_result.json", "w"), indent=1)
for k, v in res.items(): print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
