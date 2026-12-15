"""YOLOX-tiny fine-tuned to 2 classes (0 person, 1 ball). See football_base.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from football_base import FootballExp  # noqa: E402


class Exp(FootballExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.375
        self.input_size = (512, 512)
        self.test_size = (512, 512)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        # multi-scale 320-640 so one model serves 320/416/640 inputs
        self.multiscale_range = 5
        self.random_size = (10, 20)
        self.mosaic_scale = (0.5, 1.5)
        self.enable_mixup = False
