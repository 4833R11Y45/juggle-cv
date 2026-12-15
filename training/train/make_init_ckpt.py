"""Turn a Megvii COCO YOLOX checkpoint into a 2-class (person, ball) initial
checkpoint by keeping the rows of COCO class 0 (person) and 32 (sports ball)
in every head.cls_preds.* tensor. Everything else is copied unchanged.

  python make_init_ckpt.py yolox_s.pth yolox_s_2cls_init.pth
"""

import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")
sd = ck["model"] if "model" in ck else ck
keep = torch.tensor([0, 32])
out = {}
for k, v in sd.items():
    if ".cls_preds." in k:
        out[k] = v[keep].clone()
    else:
        out[k] = v
torch.save({"model": out, "start_epoch": 0}, dst)
print("written", dst, sum(v.numel() for v in out.values()), "params")
