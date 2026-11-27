"""Confidence intervals and paired significance test for the two selected models.

Lesion-level bootstrap (lesions are resampled, not images, because images of the same
lesion are correlated) and an exact McNemar test on the paired test predictions.

    python -m src.stats   ->  results/statistics.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import CFG, CLASSES

N_BOOT = 2000
MEL = CLASSES.index("mel")


def metrics(y, p):
    mel = y == MEL
    return {
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", labels=range(len(CLASSES)), zero_division=0),
        "mel_recall": float((p[mel] == MEL).mean()),
    }


def ci(values):
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def main():
    res = CFG["paths"]["results_dir"]
    sel = json.load(open(os.path.join(res, "final_selection.json")))
    runs = [sel["efficientnet"]["selected_run"], sel["resnet50"]["selected_run"]]
    preds = [pd.read_csv(os.path.join(res, r, "test_predictions.csv")) for r in runs]
    assert list(preds[0].image_id) == list(preds[1].image_id)

    y = preds[0].label.values
    pa, pb = preds[0].pred.values, preds[1].pred.values
    lesions = preds[0].lesion_id.values
    groups = {l: np.flatnonzero(lesions == l) for l in np.unique(lesions)}
    keys = np.array(list(groups))

    rng = np.random.default_rng(CFG["seed"])
    boot = {r: {k: [] for k in metrics(y, pa)} for r in runs + ["difference"]}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[l] for l in rng.choice(keys, len(keys))])
        ma, mb = metrics(y[idx], pa[idx]), metrics(y[idx], pb[idx])
        for k in ma:
            boot[runs[0]][k].append(ma[k])
            boot[runs[1]][k].append(mb[k])
            boot["difference"][k].append(mb[k] - ma[k])

    point = {runs[0]: metrics(y, pa), runs[1]: metrics(y, pb)}
    out = {"method": f"lesion-level bootstrap, {N_BOOT} resamples, seed {CFG['seed']}; exact McNemar test",
           "test_images": int(len(y)), "test_lesions": int(len(keys)), "difference": f"{runs[1]} minus {runs[0]}"}
    for r in runs:
        out[r] = {k: {"value": round(float(v), 4), "ci95": ci(boot[r][k])} for k, v in point[r].items()}
    out["difference_ci95"] = {k: {"value": round(point[runs[1]][k] - point[runs[0]][k], 4), "ci95": ci(v)}
                              for k, v in boot["difference"].items()}

    only_a = int(((pa == y) & (pb != y)).sum())
    only_b = int(((pa != y) & (pb == y)).sum())
    out["mcnemar"] = {"only_" + runs[0] + "_correct": only_a, "only_" + runs[1] + "_correct": only_b,
                      "p_value": round(float(binomtest(only_a, only_a + only_b).pvalue), 5)}
    mel = y == MEL
    a_mel, b_mel = pa[mel] == MEL, pb[mel] == MEL
    m_a, m_b = int((a_mel & ~b_mel).sum()), int((~a_mel & b_mel).sum())
    out["mcnemar_melanoma"] = {"only_" + runs[0] + "_found": m_a, "only_" + runs[1] + "_found": m_b,
                               "p_value": round(float(binomtest(m_a, m_a + m_b).pvalue), 5)}

    path = os.path.join(res, "statistics.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
