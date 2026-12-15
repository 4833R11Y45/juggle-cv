"""Every profile loads, names pinned model files, and matches the pins when present."""

import importlib.util
from pathlib import Path

import pytest

from juggle_cv.config import load_config, load_profiles

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("download_models", ROOT / "scripts" / "download_models.py")
dm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dm)


@pytest.mark.parametrize("name", sorted(load_profiles()))
def test_profile_loads_and_models_are_pinned(name):
    cfg = load_config(profile=name)
    assert cfg.models.profile == name
    mc = cfg.models
    assert {"person", "ball"} <= set(mc.detector_classes)
    stems = [mc.detector, mc.pose] + ([mc.person_detector] if mc.person_detector else [])
    if mc.person_detector:
        assert cfg.person.propagate, "a separate person detector needs propagation"
    for stem in stems:
        fname = f"{stem}.onnx"
        assert fname in dm.PINS, f"{fname} has no SHA-256 pin in scripts/download_models.py"
        path = ROOT / mc.model_dir / fname
        if path.exists():  # models are not in the repository; check them when present
            assert dm.sha256(path) == dm.PINS[fname], f"{fname} does not match its pin"


def test_required_profiles_exist():
    assert {"pretrained", "accurate", "finetuned_s", "mobile", "mobile_split"} <= set(load_profiles())
