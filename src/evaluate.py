"""Test-set evaluation, validation-based run selection and run comparison.

    python -m src.evaluate --model resnet50_tuned      # test metrics
    python -m src.evaluate --model resnet50_tuned --val
    python -m src.evaluate --select
    python -m src.evaluate --compare
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import data  # noqa: E402
from src.config import CFG, CLASSES  # noqa: E402
from src.model import PREPROCESS, arch_of  # noqa: E402

RUNS = ["efficientnet", "efficientnet_tuned", "resnet50", "resnet50_tuned"]
LABELS = list(range(len(CLASSES)))


def plot_confusion(cm, out_png, title):
    rows = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, rows, out=np.zeros(cm.shape, dtype=float), where=rows > 0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, mat, fmt, sub in [(axes[0], cm, "d", "counts"), (axes[1], cm_norm, ".2f", "row-normalised (recall)")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(LABELS, CLASSES)
        ax.set_yticks(LABELS, CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(sub)
        thresh = mat.max() / 2
        for i in LABELS:
            for j in LABELS:
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=9,
                        color="white" if mat[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _load(name):
    return tf.keras.models.load_model(os.path.join(CFG["paths"]["models_dir"], f"{name}.keras"))


def evaluate_val(name):
    """Validation metrics; only used to choose between runs."""
    _, val_df, _ = data.load_splits()
    probs = _load(name).predict(data.make_dataset(val_df, preprocess=PREPROCESS[arch_of(name)]), verbose=0)
    y, p = val_df["label"].values, probs.argmax(axis=1)
    _, _, mf, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    mel_recall = precision_recall_fscore_support(y, p, labels=[CLASSES.index("mel")], zero_division=0)[1][0]
    out = {"model": name, "split": "val", "val_images": int(len(y)),
           "accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
           "macro_f1": float(mf), "mel_recall": float(mel_recall)}
    json.dump(out, open(os.path.join(CFG["paths"]["results_dir"], name, "val_metrics.json"), "w"), indent=2)
    print(json.dumps(out))
    return out


def select():
    """Pick baseline or tuned per architecture by validation balanced accuracy."""
    sel = {}
    for arch in ["efficientnet", "resnet50"]:
        cands = []
        for run in (arch, arch + "_tuned"):
            f = os.path.join(CFG["paths"]["results_dir"], run, "val_metrics.json")
            if os.path.exists(f):
                cands.append(json.load(open(f)))
        best = max(cands, key=lambda m: m["balanced_accuracy"])
        sel[arch] = {"selected_run": best["model"], "criterion": "validation balanced accuracy",
                     "candidates": {m["model"]: round(m["balanced_accuracy"], 4) for m in cands}}
    json.dump(sel, open(os.path.join(CFG["paths"]["results_dir"], "final_selection.json"), "w"), indent=2)
    print(json.dumps(sel, indent=2))
    return sel


def evaluate(name):
    res_dir = os.path.join(CFG["paths"]["results_dir"], name)
    os.makedirs(res_dir, exist_ok=True)
    _, _, test_df = data.load_splits()
    probs = _load(name).predict(data.make_dataset(test_df, preprocess=PREPROCESS[arch_of(name)]), verbose=0)
    y_true, y_pred = test_df["label"].values, probs.argmax(axis=1)

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    metrics = {
        "model": name,
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "weighted_precision": float(wp), "weighted_recall": float(wr), "weighted_f1": float(wf),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
    }
    report = classification_report(y_true, y_pred, labels=LABELS, target_names=CLASSES, digits=4, zero_division=0)

    with open(os.path.join(res_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(res_dir, "report.txt"), "w") as fh:
        fh.write(f"Model: {name}\nTest images: {len(y_true)}\n\n{report}\n")
    plot_confusion(cm, os.path.join(res_dir, "confusion_matrix.png"), f"{name} — test set confusion matrix")

    pred_df = test_df[["image_id", "lesion_id", "dx", "label"]].copy()
    pred_df["pred"] = y_pred
    pred_df["pred_dx"] = [CLASSES[i] for i in y_pred]
    pred_df["confidence"] = probs.max(axis=1)
    for i, c in enumerate(CLASSES):
        pred_df["p_" + c] = probs[:, i]
    pred_df.to_csv(os.path.join(res_dir, "test_predictions.csv"), index=False)

    print(report)
    print(f"accuracy={metrics['accuracy']:.4f} macro_f1={mf:.4f} macro_recall={mr:.4f}")
    return metrics


def compare():
    res = CFG["paths"]["results_dir"]
    sel_file = os.path.join(res, "final_selection.json")
    selected = {v["selected_run"] for v in json.load(open(sel_file)).values()} if os.path.exists(sel_file) else set()
    rows = []
    for name in RUNS:
        d = os.path.join(res, name)
        if not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        m = json.load(open(os.path.join(d, "metrics.json")))
        t = json.load(open(os.path.join(d, "train_info.json")))
        vf = os.path.join(d, "val_metrics.json")
        v = json.load(open(vf)) if os.path.exists(vf) else {}
        rows.append({
            "model": name,
            "variant": t.get("variant", "baseline"),
            "selected_by_val": name in selected,
            "val_balanced_accuracy": round(v["balanced_accuracy"], 4) if v else None,
            "accuracy": round(m["accuracy"], 4),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "macro_precision": round(m["macro_precision"], 4),
            "macro_recall": round(m["macro_recall"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "weighted_f1": round(m["weighted_f1"], 4),
            "mel_recall": round(m["per_class"]["mel"]["recall"], 4),
            "params_total": t["params_total"],
            "epochs_stage1": t["stage1_epochs_run"],
            "epochs_stage2": t["stage2_epochs_run"],
            "training_time_min": round(t["total_time_sec"] / 60, 1),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "comparison.csv"), index=False)
    print(df.to_string(index=False))

    keys = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"]
    x = np.arange(len(keys))
    bw = 0.8 / len(df)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for k, (_, row) in enumerate(df.iterrows()):
        vals = [row[c] for c in keys]
        bars = ax.bar(x + (k - (len(df) - 1) / 2) * bw, vals, bw, label=row["model"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [k.replace("_", "\n") for k in keys])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Test-set comparison of all training runs (HAM10000, lesion-wise split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(res, "comparison.png"), dpi=200)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=RUNS)
    p.add_argument("--val", action="store_true")
    p.add_argument("--select", action="store_true")
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()
    if a.compare:
        compare()
    elif a.select:
        select()
    elif a.val:
        evaluate_val(a.model)
    else:
        evaluate(a.model)
