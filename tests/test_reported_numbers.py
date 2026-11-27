"""Re-run the statistics scripts on the saved predictions and compare with the reported files."""
import json
import os
import shutil

import pytest

from src.config import CFG

RES = CFG["paths"]["results_dir"]
RUNS = ["efficientnet", "efficientnet_tuned", "resnet50", "resnet50_tuned"]
needed = [os.path.join(RES, r, f) for r in RUNS for f in ("test_predictions.csv", "metrics.json")]
pytestmark = pytest.mark.skipif(not all(map(os.path.exists, needed)), reason="results not available")


@pytest.fixture
def results_copy(tmp_path):
    for r in RUNS:
        os.makedirs(tmp_path / r)
        for f in ("test_predictions.csv", "metrics.json"):
            shutil.copy(os.path.join(RES, r, f), tmp_path / r / f)
    shutil.copy(os.path.join(RES, "final_selection.json"), tmp_path / "final_selection.json")
    saved = CFG["paths"]["results_dir"]
    CFG["paths"]["results_dir"] = str(tmp_path)
    try:
        yield tmp_path
    finally:
        CFG["paths"]["results_dir"] = saved


@pytest.mark.parametrize("module, filename", [("src.stats", "statistics.json"),
                                              ("src.analysis", "confidence_analysis.json")])
def test_reported_statistics_are_reproducible(results_copy, module, filename):
    import importlib
    importlib.import_module(module).main()
    assert json.load(open(results_copy / filename)) == json.load(open(os.path.join(RES, filename)))


def test_bootstrap_interval_contains_point_estimate():
    st = json.load(open(os.path.join(RES, "statistics.json")))
    for run in ("efficientnet_tuned", "resnet50_tuned"):
        for m in st[run].values():
            assert m["ci95"][0] <= m["value"] <= m["ci95"][1]
