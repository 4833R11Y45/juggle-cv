"""Shared YOLOX experiment settings for the two-class football detector.

Classes (index order of the network output): 0 = person, 1 = ball.
Data: COCO-format json built by training/data/build_dataset.py in
~/football_cv_data/yolox_ds/{annotations,train,val}.
Initialisation: Megvii COCO weights; the class-prediction rows of COCO
`person` (0) and `sports ball` (32) are copied into the new 2-class head
(see training/train.py), so the model starts as the baseline restricted to the
two classes instead of a random head.
"""

import os
import random

import cv2
import numpy as np
from yolox.data import COCODataset
from yolox.exp import Exp as BaseExp

DATA_DIR = os.environ.get("FOOTBALL_DS", os.path.expanduser("~/football_cv_data/yolox_ds"))


def motion_blur(img, rng):
    k = int(rng.integers(5, 26)) | 1
    ang = rng.uniform(0, 180)
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(img, -1, ker)


class AugCOCODataset(COCODataset):
    """COCODataset + domain augmentation applied before mosaic/affine:
    - p_blur: linear motion blur (kernel 5-25 px, random angle) on the whole
      image or only inside ball boxes (ball moving, body sharp);
    - p_occ: an elliptical patch copied from elsewhere in the same image is
      pasted over 20-50 % of one ball box (foot/leg occlusion stand-in).
    Labels are left unchanged (the occluded ball is still labelled in full).
    """

    p_blur = 0.35
    p_occ = 0.15

    def pull_item(self, index):
        img, label, img_info, img_id = super().pull_item(index)
        rng = np.random.default_rng(random.getrandbits(32))
        balls = label[label[:, 4] == 1] if len(label) else label
        if rng.random() < self.p_blur:
            if len(balls) and rng.random() < 0.6:
                for b in balls:
                    x1, y1, x2, y2 = [int(v) for v in b[:4]]
                    pad = int(0.6 * max(x2 - x1, y2 - y1)) + 2
                    X1, Y1 = max(0, x1 - pad), max(0, y1 - pad)
                    X2, Y2 = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
                    if X2 - X1 > 4 and Y2 - Y1 > 4:
                        img[Y1:Y2, X1:X2] = motion_blur(img[Y1:Y2, X1:X2], rng)
            else:
                img = motion_blur(img, rng)
        if len(balls) and rng.random() < self.p_occ:
            b = balls[rng.integers(len(balls))]
            x1, y1, x2, y2 = [int(v) for v in b[:4]]
            w, h = x2 - x1, y2 - y1
            if w > 8 and h > 8:
                frac = rng.uniform(0.2, 0.5)
                pw, ph = max(4, int(w * frac * 1.6)), max(4, int(h * 1.2))
                if rng.random() < 0.5:
                    pw, ph = max(4, int(w * 1.2)), max(4, int(h * frac * 1.6))
                H, W = img.shape[:2]
                if pw < W and ph < H:
                    sx, sy = int(rng.integers(0, W - pw)), int(rng.integers(0, H - ph))
                    patch = img[sy:sy + ph, sx:sx + pw].copy()
                    side = rng.integers(4)
                    px = x1 - pw // 2 if side == 0 else x2 - pw // 2 if side == 1 else x1 + int(rng.integers(0, max(1, w - pw + 1)))
                    py = y1 + int(rng.integers(0, max(1, h - ph + 1))) if side < 2 else (y1 - ph // 2 if side == 2 else y2 - ph // 2)
                    px, py = int(np.clip(px, 0, W - pw)), int(np.clip(py, 0, H - ph))
                    mask = np.zeros((ph, pw), np.uint8)
                    cv2.ellipse(mask, (pw // 2, ph // 2), (pw // 2, ph // 2), 0, 0, 360, 255, -1)
                    roi = img[py:py + ph, px:px + pw]
                    roi[mask > 0] = patch[mask > 0]
        return img, label, img_info, img_id


class FootballExp(BaseExp):
    def __init__(self):
        super().__init__()
        self.num_classes = 2
        self.data_dir = DATA_DIR
        self.train_ann = "train.json"
        self.val_ann = "val.json"
        # FOOTBALL_EPOCHS shortens the schedule for time-boxed cloud runs (no-aug = last 20 %)
        self.max_epoch = int(os.environ.get("FOOTBALL_EPOCHS", "40"))
        self.no_aug_epochs = max(2, self.max_epoch // 5)
        self.warmup_epochs = 1 if self.max_epoch < 20 else 2
        self.basic_lr_per_img = 0.01 / 64.0
        self.eval_interval = int(os.environ.get("FOOTBALL_EVAL_INTERVAL", "5"))
        self.print_interval = 50
        self.save_history_ckpt = False
        self.seed = 42
        self.mosaic_scale = (0.3, 2.0)
        self.degrees = 10.0
        self.enable_mixup = True
        self.mixup_prob = 0.5
        self.data_num_workers = int(os.environ.get("FOOTBALL_WORKERS", "4"))

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import TrainTransform
        return AugCOCODataset(
            data_dir=self.data_dir, json_file=self.train_ann, name="train", img_size=self.input_size,
            preproc=TrainTransform(max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob),
            cache=cache, cache_type=cache_type)

    def get_eval_dataset(self, **kwargs):
        from yolox.data import ValTransform
        legacy = kwargs.get("legacy", False)
        return COCODataset(data_dir=self.data_dir, json_file=self.val_ann, name="val",
                           img_size=self.test_size, preproc=ValTransform(legacy=legacy))
