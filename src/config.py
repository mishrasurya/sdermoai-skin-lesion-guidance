"""Loads config.yaml; paths are made absolute relative to the project root."""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    with open(path or os.path.join(ROOT, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = os.path.join(ROOT, value)
    cfg["app"]["model_file"] = os.path.join(ROOT, cfg["app"]["model_file"])
    return cfg


CFG = load_config()
CLASSES = CFG["classes"]
