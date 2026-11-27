"""Train/serve preprocessing check (reproduces the defect found in the project review).

Compares, on a fixed random sample of test images, the predictions of the evaluation pipeline
with (a) the app's first version (Pillow bilinear resize) and (b) the current shared function.

    PYTHONPATH=. python tools/preprocessing_check.py   ->  results/preprocessing_check.json
"""
import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image

from src import data
from src.config import CFG
from src.model import PREPROCESS, arch_of

RUN = "efficientnet_tuned"  # model served by the first app version
N, SEED = 300, 1


def predict(model, x):
    pre = PREPROCESS[arch_of(RUN)]
    return model.predict(pre(x) if pre else x, verbose=0, batch_size=32)


def main():
    _, _, test = data.load_splits()
    sample = test.sample(N, random_state=SEED)
    model = tf.keras.models.load_model(os.path.join(CFG["paths"]["models_dir"], f"{RUN}.keras"))

    p_eval = model.predict(data.make_dataset(sample, preprocess=PREPROCESS[arch_of(RUN)]), verbose=0)
    x_pil = np.stack([np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR), dtype="float32")
                      for p in sample.path])
    x_new = np.stack([data.image_bytes_to_model_input(open(p, "rb").read()) for p in sample.path])
    p_pil, p_new = predict(model, x_pil), predict(model, x_new)

    y = sample.label.values
    out = {
        "model": RUN, "test_images_sampled": N, "sample_seed": SEED,
        "old_app_pillow_resize": {
            "different_predicted_class": int((p_pil.argmax(1) != p_eval.argmax(1)).sum()),
            "mean_abs_probability_difference": round(float(np.abs(p_pil - p_eval).mean()), 4),
            "accuracy": round(float((p_pil.argmax(1) == y).mean()), 4)},
        "current_shared_function": {
            "different_predicted_class": int((p_new.argmax(1) != p_eval.argmax(1)).sum()),
            "max_abs_probability_difference": float(np.abs(p_new - p_eval).max())},
        "evaluation_pipeline_accuracy": round(float((p_eval.argmax(1) == y).mean()), 4),
    }
    json.dump(out, open(os.path.join(CFG["paths"]["results_dir"], "preprocessing_check.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
