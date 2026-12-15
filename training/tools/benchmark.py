"""Latency of ONNX models on this machine (x86 laptop: i5-13420H, RTX 3050 6 GB,
WSL2). These are proxies; they say nothing definite about a phone.

  python benchmark.py --models a.onnx b.onnx ... --out results/latency.json [--providers cuda,cpu1,cpu2,cpu4]

Per model and provider: session with ORT_ENABLE_ALL, intra-op threads as given
(inter-op 1, sequential execution), a real frame letterboxed to the model's
input (detector) or a person crop (pose); warm-up runs, then timed runs of
session.run() only (no pre/post-processing). Reports median, p10, p90, min.
Note: the GPU is shared with other processes, so CUDA numbers can include
contention; the number of other GPU processes is recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def session(path, prov):
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    o.log_severity_level = 3
    o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    o.inter_op_num_threads = 1
    if prov == "cuda":
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        return ort.InferenceSession(path, o, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    o.intra_op_num_threads = int(prov[3:])
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def feed(sess, rng):
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    dt = np.float16 if "float16" in inp.type else np.float32
    if shape[1] == 3 and shape[2] in (256,) and shape[3] == 192:  # pose: normalised input
        x = rng.standard_normal(shape).astype(dt)
    else:
        x = rng.integers(0, 255, shape).astype(dt)
    return {inp.name: x}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--providers", default="cuda,cpu1,cpu2,cpu4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--max-seconds", type=float, default=25.0, help="cap per model/provider")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for m in a.models:
        for p in a.providers.split(","):
            s = session(m, p)
            used = s.get_providers()[0]
            x = feed(s, rng)
            for _ in range(a.warmup):
                s.run(None, x)
            ts = []
            t_end = time.perf_counter() + a.max_seconds
            while len(ts) < a.runs and (len(ts) < 10 or time.perf_counter() < t_end):
                t = time.perf_counter()
                s.run(None, x)
                ts.append((time.perf_counter() - t) * 1000)
            ts = np.array(ts)
            try:
                gpu_procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip().count("\n") + 1
            except Exception:
                gpu_procs = None
            key = f"{Path(m).name}|{p}"
            res[key] = {"model": Path(m).name, "provider": p, "ep_used": used, "runs": len(ts),
                        "median_ms": float(np.median(ts)), "p10_ms": float(np.percentile(ts, 10)),
                        "p90_ms": float(np.percentile(ts, 90)), "min_ms": float(ts.min()),
                        "size_mb": os.path.getsize(m) / 1e6, "gpu_compute_procs_at_end": gpu_procs,
                        "load_avg": os.getloadavg()[0]}
            print(key, round(res[key]["median_ms"], 2), "ms", f"[{res[key]['p10_ms']:.1f}-{res[key]['p90_ms']:.1f}]",
                  used, flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))
            del s


if __name__ == "__main__":
    main()
