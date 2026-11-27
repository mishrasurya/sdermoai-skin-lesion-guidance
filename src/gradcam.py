"""Grad-CAM heatmaps (Selvaraju et al., 2017) and example figures.

    python -m src.gradcam --model resnet50_tuned
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.config import CFG  # noqa: E402
from src.data import image_bytes_to_model_input, image_path  # noqa: E402
from src.model import LAST_CONV, PREPROCESS, arch_of  # noqa: E402


def make_gradcam_model(model, run_name):
    conv = model.get_layer(LAST_CONV[arch_of(run_name)]).output
    return tf.keras.Model(model.inputs, [conv, model.output])


def load_image(path):
    with open(path, "rb") as fh:
        return image_bytes_to_model_input(fh.read())


def gradcam(grad_model, img, run_name, class_index=None):
    """Returns (heatmap in 0..1 at feature-map resolution, class probabilities)."""
    x = img[None, ...]
    pre = PREPROCESS[arch_of(run_name)]
    if pre is not None:
        x = pre(x.copy())
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(tf.convert_to_tensor(x), training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), preds[0].numpy()


def overlay(img, cam, alpha=0.4):
    heat = tf.image.resize(cam[..., None], img.shape[:2]).numpy()[..., 0]
    out = (1 - alpha) * img + alpha * cm.jet(heat)[..., :3] * 255.0
    return np.clip(out, 0, 255).astype("uint8")


def save_examples(run_name, n_correct=3, n_wrong=3):
    """Overlays for the most confident correct predictions (one per class) and random errors."""
    res = CFG["paths"]["results_dir"]
    out_dir = os.path.join(res, "gradcam", run_name)
    os.makedirs(out_dir, exist_ok=True)
    model = tf.keras.models.load_model(os.path.join(CFG["paths"]["models_dir"], f"{run_name}.keras"))
    gm = make_gradcam_model(model, run_name)
    pred = pd.read_csv(os.path.join(res, run_name, "test_predictions.csv"))

    correct = pred[pred.label == pred.pred].sort_values("confidence", ascending=False)
    correct = correct.groupby("dx").head(1).head(n_correct)
    errors = pred[pred.label != pred.pred]
    wrong = errors.sample(n=min(n_wrong, len(errors)), random_state=np.random.RandomState(CFG["seed"]))
    chosen = pd.concat([correct.assign(kind="correct"), wrong.assign(kind="wrong")])

    fig, axes = plt.subplots(2, len(chosen), figsize=(3 * len(chosen), 7.0), gridspec_kw={"hspace": 0.25})
    stats = []
    for k, row in enumerate(chosen.itertuples()):
        img = load_image(image_path(row.image_id))
        cam, probs = gradcam(gm, img, run_name)
        ov = overlay(img, cam)
        stats.append({"image_id": row.image_id, "kind": row.kind, "true": row.dx, "pred": row.pred_dx,
                      "conf": round(float(probs.max()), 4), "cam_min": float(cam.min()),
                      "cam_max": float(cam.max()), "cam_std": float(cam.std())})
        plt.imsave(os.path.join(out_dir, f"{row.kind}_{row.image_id}_true-{row.dx}_pred-{row.pred_dx}.png"), ov)
        axes[0, k].imshow(img.astype("uint8"))
        axes[0, k].set_title(f"{row.kind}\ntrue={row.dx}", fontsize=9)
        axes[1, k].imshow(ov)
        axes[1, k].set_title(f"pred={row.pred_dx} ({probs.max():.2f})", fontsize=9)
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    fig.suptitle(f"Grad-CAM examples — {run_name} (top: input, bottom: overlay)")
    fig.tight_layout()
    fig.savefig(os.path.join(res, "gradcam", f"{run_name}_gradcam_grid.png"), dpi=200)
    pd.DataFrame(stats).to_csv(os.path.join(out_dir, "gradcam_stats.csv"), index=False)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50_tuned",
                   choices=["efficientnet", "efficientnet_tuned", "resnet50", "resnet50_tuned"])
    save_examples(p.parse_args().model)
