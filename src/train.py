"""Two-stage transfer learning (frozen backbone, then partial fine-tuning).

    python -m src.train --model efficientnet [--variant tuned] [--smoke]
"""
import argparse
import json
import os
import platform
import random
import time

import matplotlib
import numpy as np
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import data  # noqa: E402
from src.config import CFG, CLASSES  # noqa: E402
from src.model import PREPROCESS, build_model, count_params, freeze_base, unfreeze_last  # noqa: E402


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def callbacks(ckpt_path, log_path, es_patience=None, lr_patience=None):
    t = CFG["training"]
    return [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=es_patience or t["early_stopping_patience"],
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=t["reduce_lr_factor"],
                                             patience=lr_patience or t["reduce_lr_patience"],
                                             min_lr=1e-7, verbose=1),
        tf.keras.callbacks.CSVLogger(log_path),
    ]


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def plot_curves(history, stage1_epochs, out_png, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        ep = range(1, len(history[key]) + 1)
        ax.plot(ep, history[key], label=f"train {key}")
        ax.plot(ep, history["val_" + key], label=f"val {key}")
        ax.axvline(stage1_epochs + 0.5, color="gray", ls="--", lw=1, label="start of stage 2")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key.capitalize())
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def train(arch, smoke=False, variant="baseline"):
    """variant='tuned' reuses the baseline's stage-1 weights and runs config 'stage2_tuned'."""
    set_seeds(CFG["seed"])
    t = CFG["training"]
    name = arch if variant == "baseline" else f"{arch}_tuned"
    s2 = t["stage2"] if variant == "baseline" else t["stage2_tuned"]
    suffix = "_smoke" if smoke else ""
    res_dir = os.path.join(CFG["paths"]["results_dir"], name + suffix)
    final_path = os.path.join(CFG["paths"]["models_dir"], f"{name}{suffix}.keras")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(CFG["paths"]["models_dir"], exist_ok=True)

    train_df, val_df, _ = data.load_splits()
    if smoke:
        train_df = train_df.groupby("dx").head(20)
        val_df = val_df.groupby("dx").head(5)
    train_ds = data.make_dataset(train_df, training=True, preprocess=PREPROCESS[arch])
    val_ds = data.make_dataset(val_df, preprocess=PREPROCESS[arch])
    cw = data.class_weights(train_df)
    print(f"train={len(train_df)} val={len(val_df)} class_weights={ {CLASSES[k]: round(v, 3) for k, v in cw.items()} }")

    model, base_layers = build_model(arch)
    gpus = tf.config.list_physical_devices("GPU")
    print("device:", gpus or "CPU")

    freeze_base(base_layers)
    compile_model(model, t["stage1"]["learning_rate"])
    total_p, train_p1 = count_params(model)

    if variant == "baseline":
        print(f"stage 1: frozen backbone, lr={t['stage1']['learning_rate']}")
        t0 = time.time()
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=1 if smoke else t["stage1"]["max_epochs"],
                       class_weight=cw, verbose=2,
                       callbacks=callbacks(os.path.join(res_dir, "stage1_best.keras"),
                                           os.path.join(res_dir, "stage1_log.csv"))).history
        time1 = time.time() - t0
    else:
        base_dir = os.path.join(CFG["paths"]["results_dir"], arch)
        print("stage 1: reusing", os.path.join(base_dir, "stage1_best.keras"))
        model.set_weights(tf.keras.models.load_model(os.path.join(base_dir, "stage1_best.keras")).get_weights())
        base_info = json.load(open(os.path.join(base_dir, "train_info.json")))
        base_hist = json.load(open(os.path.join(base_dir, "history.json")))
        h1 = {k: v[:base_info["stage1_epochs_run"]] for k, v in base_hist.items()}
        time1 = base_info["stage1_time_sec"]

    print(f"stage 2 ({variant}): last {s2['unfreeze_last']} layers, lr={s2['learning_rate']}")
    unfreeze_last(base_layers, s2["unfreeze_last"])
    compile_model(model, s2["learning_rate"])
    _, train_p2 = count_params(model)
    t0 = time.time()
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=1 if smoke else s2["max_epochs"],
                   class_weight=cw, verbose=2,
                   callbacks=callbacks(final_path, os.path.join(res_dir, "stage2_log.csv"),
                                       s2.get("early_stopping_patience"), s2.get("reduce_lr_patience"))).history
    time2 = time.time() - t0
    model.save(final_path)  # best weights restored by EarlyStopping

    hist = {k: [float(v) for v in list(h1[k]) + h2[k]] for k in ["accuracy", "val_accuracy", "loss", "val_loss"]}
    info = {
        "model": name,
        "variant": variant,
        "stage1_reused_from_baseline": variant != "baseline",
        "stage1_epochs_run": len(h1["loss"]),
        "stage2_epochs_run": len(h2["loss"]),
        "stage1_time_sec": round(time1, 1),
        "stage2_time_sec": round(time2, 1),
        "total_time_sec": round(time1 + time2, 1),
        "params_total": total_p,
        "params_trainable_stage1": train_p1,
        "params_trainable_stage2": train_p2,
        "best_val_loss_stage1": float(min(h1["val_loss"])),
        "best_val_loss_stage2": float(min(h2["val_loss"])),
        "device": f"GPU {[g.name for g in gpus]}" if gpus else "CPU",
        "machine": platform.platform(),
        "tensorflow": tf.__version__,
        "train_images": len(train_df),
        "val_images": len(val_df),
        "class_weights": {CLASSES[k]: v for k, v in cw.items()},
        "settings": {"stage1": t["stage1"], "stage2": s2},
        "smoke_test": smoke,
    }
    with open(os.path.join(res_dir, "history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    with open(os.path.join(res_dir, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    plot_curves(hist, info["stage1_epochs_run"], os.path.join(res_dir, "curves.png"), f"{name} training curves")
    print(f"saved {final_path}; epochs {info['stage1_epochs_run']}+{info['stage2_epochs_run']}, "
          f"{info['total_time_sec']} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["efficientnet", "resnet50"])
    p.add_argument("--variant", default="baseline", choices=["baseline", "tuned"])
    p.add_argument("--smoke", action="store_true", help="1 epoch per stage on a tiny subset")
    a = p.parse_args()
    train(a.model, smoke=a.smoke, variant=a.variant)
