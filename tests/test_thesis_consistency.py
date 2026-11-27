"""The thesis text must match the result files, cite only verified references and reference existing figures."""
import glob
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CHAPTERS = sorted(glob.glob(os.path.join(ROOT, "thesis", "chapters", "*.md")))
pytestmark = [
    pytest.mark.skipif(not os.path.exists(os.path.join(RES, "statistics.json")), reason="results not available"),
    pytest.mark.skipif(not CHAPTERS, reason="thesis sources are not part of this repository"),
]


def _text():
    t = "\n".join(open(f, encoding="utf-8").read() for f in CHAPTERS)
    t += open(os.path.join(ROOT, "thesis", "meta.yaml"), encoding="utf-8").read()
    return t.replace("−", "-")


def _j(*p):
    return json.load(open(os.path.join(RES, *p)))


def test_key_numbers_match_result_files():
    e, r = _j("efficientnet_tuned", "metrics.json"), _j("resnet50_tuned", "metrics.json")
    st, ca, pc = _j("statistics.json"), _j("confidence_analysis.json"), _j("preprocessing_check.json")
    vr, ve = _j("resnet50_tuned", "val_metrics.json"), _j("efficientnet_tuned", "val_metrics.json")
    expected = [f"{x:.3f}" for x in (e["accuracy"], e["balanced_accuracy"], e["macro_f1"], r["accuracy"],
                                     r["balanced_accuracy"], r["macro_f1"], r["per_class"]["mel"]["recall"],
                                     e["per_class"]["mel"]["recall"], vr["balanced_accuracy"], ve["balanced_accuracy"],
                                     vr["mel_recall"], ve["mel_recall"])]
    d = st["difference_ci95"]
    expected += [f"{d['mel_recall']['value']:+.3f}", f"{d['mel_recall']['ci95'][0]:+.3f}", f"{d['balanced_accuracy']['value']:.3f}",
                 str(st["mcnemar"]["only_resnet50_tuned_correct"]), str(st["mcnemar"]["only_efficientnet_tuned_correct"]),
                 str(st["mcnemar_melanoma"]["only_resnet50_tuned_found"]), str(st["mcnemar_melanoma"]["only_efficientnet_tuned_found"]),
                 f"{ca['resnet50_tuned']['accuracy_below_threshold'] * 100:.1f}%",
                 f"{ca['resnet50_tuned']['accuracy_at_or_above_threshold'] * 100:.1f}%",
                 f"{pc['old_app_pillow_resize']['different_predicted_class']} of 300"]
    text = _text()
    missing = [v for v in expected if v not in text]
    assert not missing, f"numbers not found in thesis text: {missing}"


def test_figures_exist_and_references_are_verified():
    text = "\n".join(open(f, encoding="utf-8").read() for f in CHAPTERS)
    for path in re.findall(r"!\[.*?\]\((.*?)\)", text):
        assert os.path.exists(os.path.join(ROOT, path)), path
    verified = open(os.path.join(ROOT, "docs", "REFERENCES_VERIFIED.md"), encoding="utf-8").read()
    keys = {k.strip() for m in re.findall(r"\[@([a-z0-9_,\s]+)\]", text) for k in m.split(",")}
    assert keys and all(f"| {k} |" in verified for k in keys)


def test_no_placeholders_or_dangling_labels():
    text = "\n".join(open(f, encoding="utf-8").read() for f in CHAPTERS)
    assert "[[INFO" not in text
    defined = set(re.findall(r"\{#((?:fig|tab|eq):[\w\-]+)", text))
    for inc in re.findall(r"\{\{INCLUDE\s+(.+?)\}\}", text):
        path = os.path.join(ROOT, "thesis", inc)
        assert os.path.exists(path), inc
        defined |= set(re.findall(r"\{#((?:fig|tab|eq):[\w\-]+)", open(path, encoding="utf-8").read()))
    used = set(re.findall(r"@((?:fig|tab|eq):[\w\-]+)", text))
    assert used <= defined, used - defined
