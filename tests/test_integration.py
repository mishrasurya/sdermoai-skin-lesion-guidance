"""End-to-end run of split -> train -> evaluate -> select -> compare -> Grad-CAM on a tiny subset.

All outputs go to a temp folder; the numbers are meaningless, only the behaviour is checked.
"""
import os
import json
import shutil

import pandas as pd
import pytest

from src.config import CFG, CLASSES

RAW = CFG["paths"]["images_dir"]
META = CFG["paths"]["metadata_csv"]
pytestmark = pytest.mark.skipif(not os.path.exists(META) or len(os.listdir(RAW)) < 100,
                                reason="HAM10000 data not available")


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    saved = {k: CFG["paths"][k] for k in ("splits_dir", "models_dir", "results_dir")}
    try:
        for k in saved:
            CFG["paths"][k] = str(tmp / k)
            os.makedirs(CFG["paths"][k], exist_ok=True)

        from src import data
        m = pd.read_csv(META).groupby("dx").head(12).copy()
        m["path"] = m.image_id.map(lambda i: os.path.join(RAW, i + ".jpg"))
        m["label"] = m.dx.map({c: i for i, c in enumerate(CLASSES)})
        tr, va, te = data.split_by_lesion(m)
        data.save_splits(tr, va, te)
        yield tmp
    finally:
        for k, v in saved.items():
            CFG["paths"][k] = v


def test_full_pipeline_runs_end_to_end(sandbox):
    from src import train, evaluate, gradcam

    train.train("efficientnet", smoke=True)
    models = CFG["paths"]["models_dir"]
    results = CFG["paths"]["results_dir"]
    assert os.path.exists(os.path.join(models, "efficientnet_smoke.keras"))
    info = json.load(open(os.path.join(results, "efficientnet_smoke", "train_info.json")))
    assert info["stage1_epochs_run"] == 1 and info["stage2_epochs_run"] == 1
    assert info["params_trainable_stage2"] > info["params_trainable_stage1"]

    shutil.copy(os.path.join(models, "efficientnet_smoke.keras"), os.path.join(models, "efficientnet.keras"))
    shutil.copytree(os.path.join(results, "efficientnet_smoke"), os.path.join(results, "efficientnet"))
    m = evaluate.evaluate("efficientnet")
    for f in ("metrics.json", "report.txt", "confusion_matrix.png", "test_predictions.csv"):
        assert os.path.exists(os.path.join(results, "efficientnet", f))
    assert 0.0 <= m["accuracy"] <= 1.0
    assert sum(sum(r) for r in m["confusion_matrix"]) == m["test_images"]

    evaluate.evaluate_val("efficientnet")
    os.makedirs(os.path.join(results, "resnet50"), exist_ok=True)
    json.dump({"model": "resnet50", "balanced_accuracy": -1.0},
              open(os.path.join(results, "resnet50", "val_metrics.json"), "w"))
    sel = evaluate.select()
    assert sel["efficientnet"]["selected_run"] == "efficientnet"
    evaluate.compare()
    assert os.path.exists(os.path.join(results, "comparison.csv"))

    gradcam.save_examples("efficientnet", n_correct=1, n_wrong=1)
    stats = pd.read_csv(os.path.join(results, "gradcam", "efficientnet", "gradcam_stats.csv"))
    assert (stats.cam_std > 0).all()
