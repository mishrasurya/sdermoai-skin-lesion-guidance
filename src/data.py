"""HAM10000 metadata, lesion-wise split and tf.data input pipeline.

    python -m src.data    # writes data/splits/*.csv and dataset summary files
"""
import io
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from src.config import CFG, CLASSES

SEED = CFG["seed"]
IMG = CFG["image"]["size"]
BATCH = CFG["image"]["batch_size"]

# EXIF orientation -> (counter-clockwise 90° turns, mirror first)
_EXIF_FIX = {2: (0, True), 3: (2, False), 4: (2, True), 5: (1, True), 6: (3, False), 7: (3, True), 8: (1, False)}


def image_path(image_id):
    return os.path.join(CFG["paths"]["images_dir"], image_id + ".jpg")


def load_metadata():
    df = pd.read_csv(CFG["paths"]["metadata_csv"])
    df["path"] = df["image_id"].map(image_path)
    missing = df[~df["path"].map(os.path.exists)]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing['path'].iloc[0]}")
    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)})
    return df


def split_by_lesion(df):
    """70/15/15 split with all images of a lesion kept in the same part."""
    test_frac = CFG["split"]["test_fraction"]
    val_frac = CFG["split"]["val_fraction"]

    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=SEED)
    rest_idx, test_idx = next(gss.split(df, groups=df["lesion_id"]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]

    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1.0 - test_frac), random_state=SEED)
    train_idx, val_idx = next(gss.split(rest, groups=rest["lesion_id"]))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(train, val, test):
    out = CFG["paths"]["splits_dir"]
    os.makedirs(out, exist_ok=True)
    os.makedirs(CFG["paths"]["results_dir"], exist_ok=True)
    cols = ["image_id", "lesion_id", "dx", "label"]  # path is rebuilt on load
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[cols].to_csv(os.path.join(out, f"{name}.csv"), index=False)

    counts = pd.DataFrame({
        "train": train["dx"].value_counts(),
        "val": val["dx"].value_counts(),
        "test": test["dx"].value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    counts.loc["TOTAL"] = counts.sum()
    counts["all"] = counts.sum(axis=1)
    counts.to_csv(os.path.join(CFG["paths"]["results_dir"], "split_counts.csv"), index_label="class")
    return counts


def load_splits():
    d = CFG["paths"]["splits_dir"]
    parts = [pd.read_csv(os.path.join(d, f"{n}.csv")) for n in ("train", "val", "test")]
    for p in parts:
        p["path"] = p["image_id"].map(image_path)
    return tuple(parts)


def class_weights(train_df):
    w = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=train_df["label"].values)
    return {i: float(v) for i, v in enumerate(w)}


def _read_image(path, label):
    # Keras EfficientNet rescales internally, so pixels stay in 0..255.
    img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, (IMG, IMG))
    return tf.cast(img, tf.uint8), label


def image_bytes_to_model_input(image_bytes):
    """Single-image version of the pipeline, used by the web app and Grad-CAM.

    Must stay pixel-identical to _read_image (see tests/test_pipeline.py). Uploaded photos
    with an EXIF orientation tag are turned upright first.
    """
    data = tf.constant(image_bytes)
    if image_bytes[:2] == b"\xff\xd8":
        img = tf.image.decode_jpeg(data, channels=3)
    else:
        img = tf.io.decode_image(data, channels=3, expand_animations=False)

    try:
        orientation = Image.open(io.BytesIO(image_bytes)).getexif().get(274, 1)
    except Exception:
        orientation = 1
    if orientation in _EXIF_FIX:
        turns, mirror = _EXIF_FIX[orientation]
        if mirror:
            img = tf.image.flip_left_right(img)
        img = tf.image.rot90(img, k=turns)

    img = tf.image.resize(img, (IMG, IMG))
    return tf.cast(tf.cast(img, tf.uint8), tf.float32).numpy()


def _augmenter():
    a = CFG["image"]["augment"]
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip(a["flip"], seed=SEED),
        tf.keras.layers.RandomRotation(a["rotation"], seed=SEED),
        tf.keras.layers.RandomZoom(a["zoom"], seed=SEED),
    ])


def make_dataset(df, training=False, preprocess=None):
    """Batched dataset from a split DataFrame. `preprocess` is applied per batch (ResNet-50)."""
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    ds = ds.map(_read_image, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        aug = _augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    if preprocess is not None:
        ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_metadata()
    print(f"images={len(df)} lesions={df['lesion_id'].nunique()}")
    print(df["dx"].value_counts().reindex(CLASSES).to_string())

    train, val, test = split_by_lesion(df)
    print(save_splits(train, val, test).to_string())

    lesions = [set(x["lesion_id"]) for x in (train, val, test)]
    print("lesion overlap:", len(lesions[0] & lesions[1]), len(lesions[0] & lesions[2]), len(lesions[1] & lesions[2]))

    res = CFG["paths"]["results_dir"]
    summary = {
        "images": int(len(df)),
        "unique_lesions": int(df["lesion_id"].nunique()),
        "per_class": {c: int(n) for c, n in df["dx"].value_counts().reindex(CLASSES).items()},
        "split_images": {"train": len(train), "val": len(val), "test": len(test)},
        "split_lesions": {"train": len(lesions[0]), "val": len(lesions[1]), "test": len(lesions[2])},
        "class_weights": {CLASSES[i]: round(w, 4) for i, w in class_weights(train).items()},
    }
    with open(os.path.join(res, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    counts = df["dx"].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(CLASSES, counts.values, color="#4C72B0")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 60, str(v), ha="center", fontsize=9)
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of images")
    ax.set_title("HAM10000 class distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(res, "class_distribution.png"), dpi=200)
    print("saved splits to", CFG["paths"]["splits_dir"], "and summary to", res)


if __name__ == "__main__":
    main()
