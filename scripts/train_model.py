"""Train the Esteva et al. (2017)-adapted Inception-v3 binary scabies classifier.

Reads `data/processed/{mode}/split_manifest.csv` and `config/config.yaml`,
re-verifies zero patient leakage and file existence, then executes two-stage
transfer learning:
  Stage 1: Head warm-up with frozen Inception-v3 backbone (`head_lr`, `head_epochs`).
  Stage 2: Full fine-tuning with Esteva step-decay LR schedule (`finetune_lr`,
           ÷16 every 30 epochs), `ModelCheckpoint` on `val_auc`, `EarlyStopping`,
           and `CSVLogger`.

Usage (from the project root):
    python scripts/train_model.py --mode demo [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd

from scabiesml import (
    DEFAULT_CONFIG,
    ROOT,
    build_inceptionv3_model,
    compile_model,
    configure_seeds,
    esteva_step_decay_fn,
    get_mode_config,
    load_config,
    make_tf_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "full"], default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    mode, mcfg = get_mode_config(config, args.mode)
    seed = int(config["seed"])
    configure_seeds(seed, deterministic_ops=bool(config.get("deterministic_ops", False)))

    import keras
    import tensorflow as tf

    manifest_path = args.manifest or (ROOT / "data" / "processed" / mode / "split_manifest.csv")
    out_dir = args.out_dir or (ROOT / "results" / mode / "model")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = out_dir / "best_model.keras"
    head_log_path = out_dir / "head_training_log.csv"
    finetune_log_path = out_dir / "training_log.csv"
    run_meta_path = out_dir / "run_metadata.json"

    df_manifest = pd.read_csv(manifest_path)
    df_manifest["abs_path"] = df_manifest["src_path"].map(lambda p: str((ROOT / p).resolve()))
    df_manifest["y"] = (df_manifest["label"] == config["positive_label"]).astype(int)

    # Defense-in-depth validation (matching modeling notebook section 3)
    missing = [p for p in df_manifest["abs_path"] if not Path(p).is_file()]
    leaking = int((df_manifest.groupby("group")["split"].nunique() > 1).sum())
    assert set(df_manifest["label"]) == set(config["classes"]), "Unexpected class labels."
    assert set(df_manifest["split"]) == {"train", "val", "test"}, "Unexpected split names."
    assert not missing, f"Missing {len(missing)} images, e.g. {missing[:3]}"
    assert leaking == 0, f"Detected {leaking} patients leaking across splits!"

    df_train = df_manifest[df_manifest["split"] == "train"].reset_index(drop=True)
    df_val = df_manifest[df_manifest["split"] == "val"].reset_index(drop=True)

    img_size = int(mcfg["img_size"])
    batch_size = int(mcfg["batch_size"])
    train_ds = make_tf_dataset(
        df_train["abs_path"].to_numpy(),
        df_train["y"].to_numpy(),
        img_size=img_size,
        batch_size=batch_size,
        seed=seed,
        training=True,
    )
    val_ds = make_tf_dataset(
        df_val["abs_path"].to_numpy(),
        df_val["y"].to_numpy(),
        img_size=img_size,
        batch_size=batch_size,
        seed=seed,
        training=False,
    )

    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    print(f"[{mode}] TensorFlow {tf.__version__} | Keras {keras.__version__} | GPUs: {gpus}")
    print(
        f"[{mode}] Training samples: {len(df_train)} | Validation samples: {len(df_val)} | "
        f"img_size={img_size}, batch_size={batch_size}, weights={mcfg['weights']}"
    )

    t0 = time.perf_counter()
    model, backbone = build_inceptionv3_model(config, mode)
    total_params = int(model.count_params())

    # Stage 1: head warm-up with frozen backbone
    opt_cfg = config["optimizer"]
    compile_model(model, float(opt_cfg["head_lr"]), config)
    head_epochs = int(mcfg["head_epochs"])
    print(f"[{mode}] Stage 1: head warm-up for {head_epochs} epoch(s) at lr={opt_cfg['head_lr']}")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        callbacks=[keras.callbacks.CSVLogger(str(head_log_path))],
        verbose=2,
    )

    # Stage 2: full fine-tuning with Esteva step decay
    backbone.trainable = True
    finetune_lr = float(opt_cfg["finetune_lr"])
    finetune_epochs = int(mcfg["finetune_epochs"])
    patience = int(mcfg["early_stop_patience"])
    compile_model(model, finetune_lr, config)

    schedule = esteva_step_decay_fn(
        finetune_lr=finetune_lr,
        decay_factor=float(opt_cfg["lr_decay_factor"]),
        decay_every_epochs=int(opt_cfg["lr_decay_every_epochs"]),
    )
    if best_model_path.exists():
        best_model_path.unlink()

    callbacks = [
        keras.callbacks.LearningRateScheduler(schedule),
        keras.callbacks.ModelCheckpoint(
            str(best_model_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=patience,
            restore_best_weights=True,
        ),
        keras.callbacks.CSVLogger(str(finetune_log_path)),
    ]
    print(
        f"[{mode}] Stage 2: full fine-tuning for up to {finetune_epochs} epoch(s) "
        f"at lr={finetune_lr} (patience={patience})"
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        callbacks=callbacks,
        verbose=2,
    )
    if not best_model_path.exists():
        model.save(str(best_model_path))

    elapsed = round(time.perf_counter() - t0, 2)
    run_meta = {
        "mode": mode,
        "seed": seed,
        "deterministic_ops": bool(config.get("deterministic_ops", False)),
        "img_size": img_size,
        "weights": mcfg["weights"],
        "batch_size": batch_size,
        "head_epochs_configured": head_epochs,
        "finetune_epochs_configured": finetune_epochs,
        "finetune_epochs_ran": len(history.history.get("loss", [])),
        "total_params": total_params,
        "n_train": int(len(df_train)),
        "n_val": int(len(df_val)),
        "elapsed_seconds": elapsed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "gpus": gpus,
    }
    run_meta_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[{mode}] Training finished in {elapsed:.1f}s. Best model saved to {best_model_path}")


if __name__ == "__main__":
    main()
