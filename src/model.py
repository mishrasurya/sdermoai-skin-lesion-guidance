"""EfficientNetB0 / ResNet-50 classifiers with a shared GAP-dropout-softmax head."""
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import EfficientNetB0, ResNet50, resnet50

from src.config import CFG, CLASSES

IMG = CFG["image"]["size"]

LAST_CONV = {"efficientnet": "top_activation", "resnet50": "conv5_block3_out"}

# EfficientNet rescales internally; ResNet-50 preprocessing runs in the input pipeline
# (kept out of the model to avoid Lambda layers in the saved .keras file).
PREPROCESS = {"efficientnet": None, "resnet50": resnet50.preprocess_input}

BACKBONES = {"efficientnet": EfficientNetB0, "resnet50": ResNet50}


def build_model(name, weights="imagenet"):
    """Returns (model, base_layers).

    The backbone is built on the model input (input_tensor) instead of being nested, so the
    last conv layer can be fetched by name for Grad-CAM.
    """
    if name not in BACKBONES:
        raise ValueError(f"Unknown model: {name}")
    inputs = layers.Input(shape=(IMG, IMG, 3), name="image")
    base = BACKBONES[name](include_top=False, weights=weights, input_tensor=inputs)

    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(CFG["model"]["dropout"], name="dropout")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)

    base_layers = [l for l in base.layers if not isinstance(l, layers.InputLayer)]
    return Model(inputs, outputs, name=name), base_layers


def freeze_base(base_layers):
    for l in base_layers:
        l.trainable = False


def unfreeze_last(base_layers, n):
    """Unfreeze the last n backbone layers; BatchNorm stays frozen."""
    freeze_base(base_layers)
    for l in base_layers[-n:]:
        if not isinstance(l, layers.BatchNormalization):
            l.trainable = True


def arch_of(run_name):
    """'resnet50_tuned' -> 'resnet50'"""
    return run_name.split("_")[0]


def count_params(model):
    trainable = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    return int(model.count_params()), trainable
