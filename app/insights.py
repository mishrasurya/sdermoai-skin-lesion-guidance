"""Model Insights data: everything is read from the files in results/ (no hard-coded metrics)."""
import csv
import json
import os

from src.config import CFG, CLASSES

RES = CFG["paths"]["results_dir"]
LABELS = {"efficientnet": "EfficientNetB0 (baseline)", "efficientnet_tuned": "EfficientNetB0 (tuned)",
          "resnet50": "ResNet-50 (baseline)", "resnet50_tuned": "ResNet-50 (tuned)"}


def _json(*parts):
    path = os.path.join(RES, *parts)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _csv(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def line_chart(series, split_at=None, height=220, width=520, ymin=None, ymax=None):
    """Small SVG line chart. series: list of (label, values, colour)."""
    pad_l, pad_r, pad_t, pad_b = 40, 12, 10, 28
    values = [v for _, vals, _ in series for v in vals]
    lo = min(values) if ymin is None else ymin
    hi = max(values) if ymax is None else ymax
    if hi == lo:
        hi = lo + 1
    n = max(len(vals) for _, vals, _ in series)
    w, h = width - pad_l - pad_r, height - pad_t - pad_b

    def x(i):
        return pad_l + (i / max(n - 1, 1)) * w

    def y(v):
        return pad_t + (1 - (v - lo) / (hi - lo)) * h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v:.2f}</text>')
    for i in range(0, n, max(1, n // 6)):
        parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" class="tick" text-anchor="middle">{i + 1}</text>')
    if split_at:
        xs = x(split_at - 0.5)
        parts.append(f'<line x1="{xs:.1f}" x2="{xs:.1f}" y1="{pad_t}" y2="{pad_t + h}" class="split"/>')
        parts.append(f'<text x="{xs + 4:.1f}" y="{pad_t + 12}" class="tick">stage 2</text>')
    for _, vals, colour in series:
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2.2"/>')
    parts.append("</svg>")
    return "".join(parts)


def load(run):
    metrics = _json(run, "metrics.json")
    if metrics is None:
        return None
    info = _json(run, "train_info.json") or {}
    hist = _json(run, "history.json") or {}
    stats = _json("statistics.json") or {}
    conf = (_json("confidence_analysis.json") or {}).get(run)
    dataset = _json("dataset_summary.json") or {}

    cm = metrics["confusion_matrix"]
    matrix = []
    for i, row in enumerate(cm):
        total = sum(row) or 1
        matrix.append({"label": CLASSES[i],
                       "cells": [{"count": c, "rate": c / total, "diag": i == j} for j, c in enumerate(row)]})

    per_class = [{"code": c, "name": CFG["class_names"][c], **metrics["per_class"][c]} for c in CLASSES]

    curves = {}
    if hist:
        s1 = info.get("stage1_epochs_run")
        curves["accuracy"] = line_chart([("train", hist["accuracy"], "#0f9b8e"), ("val", hist["val_accuracy"], "#1e3a5f")],
                                        split_at=s1)
        curves["loss"] = line_chart([("train", hist["loss"], "#0f9b8e"), ("val", hist["val_loss"], "#1e3a5f")],
                                    split_at=s1)

    comparison = [dict(r, label=LABELS.get(r["model"], r["model"])) for r in _csv("comparison.csv")]
    splits = dataset.get("split_images", {})
    total = sum(splits.values()) or 1
    donut, start = [], 0.0
    for name, colour in (("train", "#0f9b8e"), ("val", "#2b6cb0"), ("test", "#7c3aed")):
        share = splits.get(name, 0) / total
        donut.append({"name": name, "count": splits.get(name, 0), "share": share, "colour": colour,
                      "from": start, "to": start + share})
        start += share
    per_class_counts = dataset.get("per_class", {})
    max_count = max(per_class_counts.values()) if per_class_counts else 1

    return {
        "run": run,
        "label": LABELS.get(run, run),
        "metrics": metrics,
        "info": info,
        "val": _json(run, "val_metrics.json") or {},
        "per_class": per_class,
        "matrix": matrix,
        "curves": curves,
        "comparison": comparison,
        "stats": stats,
        "conf": conf,
        "dataset": dataset,
        "donut": donut,
        "class_counts": [{"code": c, "name": CFG["class_names"][c], "count": per_class_counts.get(c, 0),
                          "share": per_class_counts.get(c, 0) / max_count} for c in CLASSES],
        "selection": _json("final_selection.json") or {},
        "gradcam_grid": os.path.exists(os.path.join(RES, "gradcam", f"{run}_gradcam_grid.png")),
    }
