"""Unit and result-integrity tests for the data pipeline, models and Grad-CAM."""
import os
import json

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import CFG, CLASSES
from src import data
from src.model import build_model, freeze_base, unfreeze_last, LAST_CONV, PREPROCESS
from src.gradcam import make_gradcam_model, gradcam, overlay

RES = CFG["paths"]["results_dir"]
RAW = CFG["paths"]["images_dir"]


# Data split (synthetic data: no files needed)
def _synthetic(n_lesions=400, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for l in range(n_lesions):
        dx = CLASSES[rng.randint(len(CLASSES))]
        for k in range(rng.randint(1, 5)):
            rows.append({"image_id": f"IMG_{l}_{k}", "lesion_id": f"L{l}", "dx": dx,
                         "label": CLASSES.index(dx)})
    return pd.DataFrame(rows)


def test_split_has_no_lesion_overlap_on_synthetic_data():
    tr, va, te = data.split_by_lesion(_synthetic())
    a, b, c = set(tr.lesion_id), set(va.lesion_id), set(te.lesion_id)
    assert not (a & b) and not (a & c) and not (b & c)


def test_split_is_repeatable_with_same_seed():
    df = _synthetic()
    s1 = data.split_by_lesion(df)
    s2 = data.split_by_lesion(df)
    for x, y in zip(s1, s2):
        assert list(x.image_id) == list(y.image_id)


def test_split_uses_every_image_once_and_fractions_are_close():
    df = _synthetic()
    tr, va, te = data.split_by_lesion(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert abs(len(te) / len(df) - 0.15) < 0.05
    assert abs(len(va) / len(df) - 0.15) < 0.05


# Class weights (Equation 3.1: w_c = N / (K * n_c))
def test_class_weights_follow_equation():
    df = _synthetic()
    w = data.class_weights(df)
    n, k = len(df), len(CLASSES)
    for i in range(k):
        n_c = (df.label == i).sum()
        assert w[i] == pytest.approx(n / (k * n_c))


def test_rarer_class_gets_bigger_weight():
    df = pd.DataFrame({"label": [0] * 90 + [1] * 10 + list(range(2, 7)) * 2})
    w = data.class_weights(df)
    assert w[1] > w[0]


# Preprocessing regression test (real images)
@pytest.mark.skipif(not os.path.exists(os.path.join(RAW, "ISIC_0024306.jpg")), reason="images not available")
def test_pipeline_keeps_pixels_in_0_255_and_shape_224():
    df = pd.DataFrame({"path": [os.path.join(RAW, f) for f in ["ISIC_0024306.jpg", "ISIC_0024307.jpg"]],
                       "label": [5, 5]})
    x, y = next(iter(data.make_dataset(df, training=False)))
    assert x.shape == (2, 224, 224, 3)
    assert x.dtype == tf.float32
    assert float(tf.reduce_max(x)) > 1.5  # regression: pixels must not be divided by 255
    assert float(tf.reduce_min(x)) >= 0.0 and float(tf.reduce_max(x)) <= 255.0


@pytest.mark.skipif(not os.path.exists(os.path.join(RAW, "ISIC_0024306.jpg")), reason="images not available")
def test_training_augmentation_changes_images_but_not_shape():
    df = pd.DataFrame({"path": [os.path.join(RAW, "ISIC_0024306.jpg")] * 4, "label": [5] * 4})
    x_plain, _ = next(iter(data.make_dataset(df, training=False)))
    x_aug, _ = next(iter(data.make_dataset(df, training=True)))
    assert x_aug.shape == x_plain.shape
    assert float(tf.reduce_mean(tf.abs(x_aug - x_plain))) > 0.0


# Model structure (weights=None: no download, fast)
@pytest.fixture(scope="module", params=["efficientnet", "resnet50"])
def built(request):
    model, base = build_model(request.param, weights=None)
    return request.param, model, base


def test_model_has_7_softmax_outputs(built):
    name, model, _ = built
    x = np.random.rand(2, 224, 224, 3).astype("float32") * 255
    if PREPROCESS[name]:
        x = PREPROCESS[name](x)
    p = model.predict(x, verbose=0)
    assert p.shape == (2, 7)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-4)


def test_model_has_no_lambda_layer(built):
    _, model, _ = built
    assert not any(isinstance(l, tf.keras.layers.Lambda) for l in model.layers)


def test_gradcam_layer_exists(built):
    name, model, _ = built
    assert model.get_layer(LAST_CONV[name]) is not None


def test_freeze_then_unfreeze_keeps_batchnorm_frozen(built):
    _, model, base = built
    freeze_base(base)
    assert not any(l.trainable for l in base)
    unfreeze_last(base, 30)
    last = base[-30:]
    assert any(l.trainable for l in last)
    assert all(not l.trainable for l in last if isinstance(l, tf.keras.layers.BatchNormalization))
    assert all(not l.trainable for l in base[:-30])


# Grad-CAM
def test_gradcam_heatmap_shape_and_range():
    model, _ = build_model("efficientnet", weights=None)
    gm = make_gradcam_model(model, "efficientnet")
    img = (np.random.rand(224, 224, 3) * 255).astype("float32")
    cam, probs = gradcam(gm, img, "efficientnet")
    assert cam.shape == (7, 7)
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
    assert probs.shape == (7,)
    ov = overlay(img, cam)
    assert ov.shape == (224, 224, 3) and ov.dtype == np.uint8


# Result integrity: thesis numbers can be recomputed from saved predictions
RUNS = [r for r in ["efficientnet", "efficientnet_tuned", "resnet50", "resnet50_tuned"]
        if os.path.exists(os.path.join(RES, r, "test_predictions.csv"))]


@pytest.mark.skipif(not RUNS, reason="no evaluated runs yet")
@pytest.mark.parametrize("run", RUNS)
def test_saved_metrics_match_saved_predictions(run):
    p = pd.read_csv(os.path.join(RES, run, "test_predictions.csv"))
    m = json.load(open(os.path.join(RES, run, "metrics.json")))
    assert m["accuracy"] == pytest.approx(accuracy_score(p.label, p.pred))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(p.label, p.pred))
    assert m["macro_f1"] == pytest.approx(f1_score(p.label, p.pred, average="macro"))


@pytest.mark.skipif(not RUNS, reason="no evaluated runs yet")
@pytest.mark.parametrize("run", RUNS)
def test_evaluation_used_exactly_the_test_split(run):
    p = pd.read_csv(os.path.join(RES, run, "test_predictions.csv"))
    _, _, test = data.load_splits()
    assert list(p.image_id) == list(test.image_id)


@pytest.mark.skipif(not os.path.exists(os.path.join(RES, "final_selection.json")), reason="no selection yet")
def test_final_model_was_selected_by_validation_not_test():
    sel = json.load(open(os.path.join(RES, "final_selection.json")))
    for arch, s in sel.items():
        assert s["criterion"] == "validation balanced accuracy"
        best = max(s["candidates"], key=s["candidates"].get)
        assert s["selected_run"] == best


@pytest.mark.skipif(not os.path.exists(os.path.join(RAW, "ISIC_0024306.jpg")), reason="images not available")
def test_app_preprocessing_matches_training_pipeline():
    from src.data import image_bytes_to_model_input
    _, _, test = data.load_splits()
    sample = test.sample(64, random_state=0)
    batches = np.concatenate([x.numpy() for x, _ in data.make_dataset(sample)])
    for row, ref in zip(sample.itertuples(), batches):
        with open(row.path, "rb") as fh:
            assert np.array_equal(image_bytes_to_model_input(fh.read()), ref)


@pytest.mark.skipif(not os.path.exists(CFG["app"]["model_file"]), reason="deployed model not available")
def test_deployed_model_reproduces_evaluated_predictions():
    from src.data import image_bytes_to_model_input
    from src.model import arch_of
    run = os.path.splitext(os.path.basename(CFG["app"]["model_file"]))[0]
    pred = pd.read_csv(os.path.join(RES, run, "test_predictions.csv")).sample(64, random_state=0)
    model = tf.keras.models.load_model(CFG["app"]["model_file"])
    x = np.stack([image_bytes_to_model_input(open(data.image_path(i), "rb").read()) for i in pred.image_id])
    if PREPROCESS[arch_of(run)]:
        x = PREPROCESS[arch_of(run)](x)
    assert (model.predict(x, verbose=0).argmax(1) == pred.pred.values).all()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_is_applied(orientation, tmp_path):
    import io
    from PIL import Image, ImageOps
    from src.data import image_bytes_to_model_input
    arr = (np.random.RandomState(1).rand(60, 90, 3) * 255).astype("uint8")
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[274] = orientation
    buf = io.BytesIO()
    im.save(buf, format="PNG", exif=exif)
    upright = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(buf.getvalue()))).convert("RGB"))
    ref = tf.cast(tf.cast(tf.image.resize(upright, (224, 224)), tf.uint8), tf.float32).numpy()
    assert np.array_equal(image_bytes_to_model_input(buf.getvalue()), ref)
