"""Prove there is no lesion_id overlap between splits."""
import os
import pytest

from src.config import CFG
from src.data import load_splits

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(CFG["paths"]["splits_dir"], "train.csv")),
    reason="Run `python -m src.data` first to create the split files")


def test_no_lesion_overlap():
    train, val, test = load_splits()
    a, b, c = set(train.lesion_id), set(val.lesion_id), set(test.lesion_id)
    assert a.isdisjoint(b)
    assert a.isdisjoint(c)
    assert b.isdisjoint(c)


def test_no_image_overlap_and_all_images_used():
    train, val, test = load_splits()
    ids = list(train.image_id) + list(val.image_id) + list(test.image_id)
    assert len(ids) == len(set(ids))          # no image twice
    assert len(ids) == 10015                  # every HAM10000 image used once


def test_split_sizes_close_to_70_15_15():
    train, val, test = load_splits()
    n = len(train) + len(val) + len(test)
    assert abs(len(train) / n - 0.70) < 0.03
    assert abs(len(val) / n - 0.15) < 0.03
    assert abs(len(test) / n - 0.15) < 0.03
