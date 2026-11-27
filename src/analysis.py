"""Confidence-threshold and melanoma-confusion summary from saved test predictions.

    python -m src.analysis   ->  results/confidence_analysis.json
"""
import json
import os

import pandas as pd

from src.config import CFG, CLASSES

RUNS = ["efficientnet_tuned", "resnet50_tuned", "efficientnet", "resnet50"]


def main():
    res = CFG["paths"]["results_dir"]
    thr = CFG["recommendation"]["min_confidence"]
    mel, nv, bkl = CLASSES.index("mel"), CLASSES.index("nv"), CLASSES.index("bkl")
    out = {"threshold": thr}
    for run in RUNS:
        f = os.path.join(res, run, "test_predictions.csv")
        if not os.path.exists(f):
            continue
        p = pd.read_csv(f)
        low = p.confidence < thr
        cm = json.load(open(os.path.join(res, run, "metrics.json")))["confusion_matrix"]
        out[run] = {
            "test_images": int(len(p)),
            "below_threshold_n": int(low.sum()),
            "below_threshold_share": round(float(low.mean()), 4),
            "accuracy_below_threshold": round(float((p[low].label == p[low].pred).mean()), 4),
            "accuracy_at_or_above_threshold": round(float((p[~low].label == p[~low].pred).mean()), 4),
            "nv_predicted_as_mel": cm[nv][mel],
            "bkl_predicted_as_mel": cm[bkl][mel],
            "mel_predicted_as_nv": cm[mel][nv],
            "mel_predicted_as_bkl": cm[mel][bkl],
            "total_predicted_mel": int(sum(r[mel] for r in cm)),
            "true_mel": int(sum(cm[mel])),
        }
    json.dump(out, open(os.path.join(res, "confidence_analysis.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
