"""Shared helpers for the Image-Based Scabies Detection pipeline.

Centralizes configuration loading, random seed setup, InceptionV3 model
construction (Esteva et al., 2017 adaptation), and clinical metric calculation
so training, evaluation, notebooks, and Quarto reports use identical logic.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"

METRIC_ORDER = [
    "accuracy",
    "balanced_accuracy",
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "f1_scabies",
]


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_mode_config(config: dict[str, Any], mode: str | None = None) -> tuple[str, dict[str, Any]]:
    chosen = mode or config["mode"]
    if chosen not in config["modes"]:
        raise ValueError(f"Unknown mode '{chosen}'. Expected one of: {list(config['modes'])}")
    return chosen, config["modes"][chosen]


def source_display_map(config: dict[str, Any]) -> dict[str, str]:
    return {s["source_code"]: s["display_name"] for s in config["sources"]}


def configure_seeds(seed: int, deterministic_ops: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import keras
    import tensorflow as tf

    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    if deterministic_ops:
        tf.config.experimental.enable_op_determinism()


def build_augmentation(config: dict[str, Any]):
    import keras
    from keras import layers

    aug = config["model"]["augmentation"]
    seed = int(config["seed"])
    return keras.Sequential(
        [
            layers.RandomRotation(
                float(aug["rotation_factor"]),
                fill_mode=str(aug["fill_mode"]),
                seed=seed,
            ),
            layers.RandomFlip(str(aug["flip_mode"]), seed=seed),
        ],
        name="esteva_augmentation",
    )


def build_inceptionv3_model(config: dict[str, Any], mode: str):
    """Build Inception-v3 + binary sigmoid head following Esteva et al. (2017)."""
    import keras
    from keras import layers

    _, mcfg = get_mode_config(config, mode)
    img_size = int(mcfg["img_size"])
    weights = mcfg["weights"]
    dropout_rate = float(config["model"]["dropout_rate"])
    freeze_bn = bool(config["model"]["freeze_batchnorm_stats"])

    backbone = keras.applications.InceptionV3(
        include_top=False,
        weights=weights,
        input_shape=(img_size, img_size, 3),
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    x = build_augmentation(config)(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="inception_preprocess")(x)
    x = backbone(x, training=False) if freeze_bn else backbone(x)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    logit = layers.Dense(1, name="scabies_logit")(x)
    prob = layers.Activation("sigmoid", dtype="float32", name="scabies_prob")(logit)
    model = keras.Model(inputs, prob, name="esteva_inception_v3_scabies")
    return model, backbone


def compile_model(model, learning_rate: float, config: dict[str, Any]) -> None:
    import keras

    opt_cfg = config["optimizer"]
    threshold = float(config["evaluation"]["decision_threshold"])
    optimizer = keras.optimizers.RMSprop(
        learning_rate=float(learning_rate),
        rho=float(opt_cfg["rho"]),
        momentum=float(opt_cfg["momentum"]),
        epsilon=float(opt_cfg["epsilon"]),
    )
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=threshold),
            keras.metrics.AUC(name="auc"),
            keras.metrics.AUC(name="auprc", curve="PR"),
        ],
    )


def esteva_step_decay_fn(finetune_lr: float, decay_factor: float, decay_every_epochs: int):
    def _schedule(epoch: int, _current_lr: float) -> float:
        return float(finetune_lr) / (float(decay_factor) ** (epoch // int(decay_every_epochs)))

    return _schedule


def make_tf_dataset(
    paths: np.ndarray,
    labels: np.ndarray,
    img_size: int,
    batch_size: int,
    seed: int,
    training: bool,
):
    import tensorflow as tf

    autotune = tf.data.AUTOTUNE

    def decode_and_resize(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (img_size, img_size))
        return tf.saturate_cast(tf.round(image), tf.uint8), label

    def to_float(image, label):
        return tf.cast(image, tf.float32), label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels.astype("float32")))
    ds = ds.map(decode_and_resize, num_parallel_calls=autotune).cache()
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    return ds.map(to_float, num_parallel_calls=autotune).batch(batch_size).prefetch(autotune)


def compute_clinical_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    has_both_classes = len(np.unique(y_true)) == 2
    auroc = float(roc_auc_score(y_true, prob)) if has_both_classes else float("nan")
    auprc = float(average_precision_score(y_true, prob)) if has_both_classes else float("nan")
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_scabies": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_test": int(len(y_true)),
        "threshold": float(threshold),
    }
