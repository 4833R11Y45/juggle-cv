"""YOLOX-nano fine-tuned to 2 classes (0 person, 1 ball). See football_base.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from football_base import FootballExp  # noqa: E402


class Exp(FootballExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.25
        self.input_size = (512, 512)
        self.test_size = (512, 512)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.multiscale_range = 5
        self.random_size = (10, 20)
        self.mosaic_scale = (0.5, 1.5)
        self.enable_mixup = False

    def get_model(self, sublinear=False):
        # as exps/default/yolox_nano.py (depthwise convolutions)
        import torch.nn as nn
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if "model" not in self.__dict__:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels, act=self.act, depthwise=True)
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_channels, act=self.act, depthwise=True)
            self.model = YOLOX(backbone, head)
        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
