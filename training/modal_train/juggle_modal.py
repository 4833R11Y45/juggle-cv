"""Modal cloud training for the YOLOX football detectors (Apache-2.0 YOLOX only).

Always `source training/modal_train/env.sh` first (pins and checks the workspace).

  modal run modal_train/juggle_modal.py::prepare            # build dataset on the volume (CPU)
  modal run modal_train/juggle_modal.py::bench              # 150 s throughput probe on T4 / A10G / L40S
  modal run --detach modal_train/juggle_modal.py::launch --sizes s,tiny,nano --gpu L40S --batch 32
  modal volume get juggle-train runs/<exp>/summary.json ...

Only public dataset images (Open Images CC BY 2.0, box2boxcam CC BY 4.0, both
downloaded inside Modal from their public URLs), the training code/configs,
the COCO-pretrained YOLOX init checkpoints and the teacher person boxes JSON
go to Modal. No project video or domain-evaluation frame is uploaded.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import modal

TR = Path(__file__).resolve().parent.parent
DATA = Path.home() / "football_cv_data"
VOL_PATH = "/root/football_cv_data"  # = Path.home()/football_cv_data inside the container
SCRATCH = tempfile.gettempdir()  # container-local disk for the unpacked dataset

app = modal.App("juggle-train")
vol = modal.Volume.from_name("juggle-train", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "opencv-python-headless==4.11.0.86",
                 "loguru", "tqdm", "thop", "ninja", "tabulate", "psutil", "tensorboard", "pycocotools",
                 "setuptools", "wheel")
    .add_local_dir(DATA / "yolox_src", "/opt/yolox", copy=True, ignore=["assets", "docs", "demo", "datasets"])
    .run_commands("cd /opt/yolox && pip install --no-deps --no-build-isolation -e .")
    .add_local_dir(TR / "data", "/opt/training/data", ignore=["__pycache__"])
    .add_local_dir(TR / "yolox_exps", "/opt/training/yolox_exps", ignore=["__pycache__"])
)

PRICE_PER_S = {"T4": 0.000150, "A10G": 0.000275, "L40S": 0.000553}  # GPU USD/s, modal.com/pricing fetched 2026-12-15
CPU_PER_S = 0.0000131  # per physical core


@app.function(image=image, cpu=8, memory=16384, timeout=60 * 60, volumes={VOL_PATH: vol})
def prepare():
    os.chdir("/opt/training")
    for cmd in (["python", "data/download_images.py", "openimages"], ["python", "data/download_images.py", "box2boxcam"],
                ["python", "data/build_dataset.py"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(" ".join(cmd), r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        vol.commit()
        if r.returncode:
            raise RuntimeError(cmd)
    return json.loads((Path(VOL_PATH) / "yolox_ds/dataset_summary.json").read_text())


@app.function(image=image, cpu=8, memory=16384, timeout=45 * 60, volumes={VOL_PATH: vol})
def prepare2(refine: bool = False):
    """Round 2: dataset + truncated close-up person crops (+ optional teacher-refined balls),
    written to yolox_ds2 and packed into ONE tar (symlinks resolved) for fast loading."""
    os.chdir("/opt/training")
    env = dict(os.environ, FOOTBALL_DS_OUT=f"{VOL_PATH}/yolox_ds2", FOOTBALL_CLOSEUPS="1",
               FOOTBALL_BALL_REFINE="1" if refine else "0")
    r = subprocess.run(["python", "data/build_dataset.py"], capture_output=True, text=True, env=env)
    print(r.returncode, r.stdout[-3000:], r.stderr[-1500:])
    if r.returncode:
        raise RuntimeError("build")
    subprocess.run(["tar", "-chf", f"{SCRATCH}/yolox_ds2.tar", "-C", VOL_PATH, "yolox_ds2"], check=True)
    subprocess.run(["cp", f"{SCRATCH}/yolox_ds2.tar", f"{VOL_PATH}/yolox_ds2.tar"], check=True)
    vol.commit()
    return json.loads((Path(VOL_PATH) / "yolox_ds2/dataset_summary.json").read_text())


def _local_copy(ds="yolox_ds"):
    """Dataset to container disk: one tar read if present (fast), else a recursive copy."""
    t = time.time()
    tar = Path(VOL_PATH) / f"{ds}.tar"
    if tar.exists():
        subprocess.run(["tar", "-xf", str(tar), "-C", SCRATCH], check=True)
    else:
        subprocess.run(["cp", "-rL", f"{VOL_PATH}/{ds}", f"{SCRATCH}/{ds}"], check=True)
    return time.time() - t


def _train(size, batch, gpu, workers, max_seconds=None, tag="", epochs=40, ds="yolox_ds"):
    exp = f"football_yolox_{size}"
    copy_s = _local_copy(ds)
    env = dict(os.environ, FOOTBALL_DS=f"{SCRATCH}/{ds}", FOOTBALL_WORKERS=str(workers),
               FOOTBALL_EPOCHS=str(epochs), FOOTBALL_EVAL_INTERVAL="3")
    run_dir = Path(VOL_PATH) / "runs" / (exp + tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    cmd = ["python", "/opt/yolox/tools/train.py", "-f", f"/opt/training/yolox_exps/{exp}.py", "-d", "1", "-b",
           str(batch), "--fp16", "-c", f"{VOL_PATH}/weights/yolox_{size}_2cls_init.pth"]
    t0 = time.time()
    with open(run_dir / "stdout.log", "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            rc = p.wait(timeout=max_seconds)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = "stopped_at_time_limit"
    secs = time.time() - t0
    log = (run_dir / "YOLOX_outputs" / exp / "train_log.txt")
    text = log.read_text() if log.exists() else ""
    it = [float(x) for x in re.findall(r"iter_time: ([\d.]+)s", text)]
    dt = [float(x) for x in re.findall(r"data_time: ([\d.]+)s", text)]
    ap = re.findall(r"Average Precision  \(AP\) @\[ IoU=0.50(?::0.95)?  \| area=   all \| maxDets=100 \] = ([\d.]+)", text)
    summary = {"exp": exp, "gpu": gpu, "batch": batch, "workers": workers, "exit": rc, "train_seconds": round(secs),
               "dataset_copy_seconds": round(copy_s),
               "median_iter_time_s": sorted(it[len(it) // 4:])[len(it[len(it) // 4:]) // 2] if it else None,
               "median_data_time_s": sorted(dt[len(dt) // 4:])[len(dt[len(dt) // 4:]) // 2] if dt else None,
               "val_ap_lines_last": ap[-2:],
               "epochs": epochs, "dataset": ds, "est_cost_usd": round((secs + copy_s) * (PRICE_PER_S[gpu] + 16 * CPU_PER_S), 3)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    vol.commit()
    print(json.dumps(summary))
    return summary


@app.function(image=image, gpu="L40S", cpu=16, memory=49152, timeout=15 * 60, volumes={VOL_PATH: vol})
def train(size: str, batch: int, gpu: str, workers: int = 14, max_seconds: int | None = None, tag: str = "",
          epochs: int = 40, ds: str = "yolox_ds"):
    """GPU and hard timeout are set per call with .with_options() from the entrypoints."""
    return _train(size, batch, gpu, workers, max_seconds, tag, epochs, ds)


@app.local_entrypoint()
def bench(size: str = "s", batch: int = 32, seconds: int = 150):
    calls = [(g, train.with_options(gpu=g, timeout=seconds + 600).spawn(size, batch, g, 8, seconds, f"_bench_{g}"))
             for g in ("T4", "A10G", "L40S")]
    for g, c in calls:
        print(g, c.get())


@app.local_entrypoint()
def launch(sizes: str = "s,tiny,nano", gpu: str = "L40S", batch: int = 32, hours: str = "0.6,0.6,0.6",
           epochs: str = "15,15,15", tag: str = "_box1", ds: str = "yolox_ds"):
    """hours: hard timeout per run (container killed); the trainer itself is stopped 5 min earlier."""
    hs = [float(h) for h in hours.split(",")]
    es = [int(e) for e in epochs.split(",")]
    calls = [(s, train.with_options(gpu=gpu, timeout=int(h * 3600)).spawn(s, batch, gpu, 14, int(h * 3600) - 300, tag, e, ds))
             for s, h, e in zip(sizes.split(","), hs, es)]
    for s, c in calls:
        print(s, c.get())
