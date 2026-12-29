"""Generate a small deterministic synthetic skin-image dataset for CI and fast
CPU verification (`mode=demo`).

The generated folder layout, filename conventions (`PAT_###_IMG_###` for
SCAB_original and `SkinDisNet_Metadata.csv` with `Patient_id`, `Image_id`,
`Leision_location` for SkinDisNet), and class hierarchy match the real public
datasets so every preprocessing, patient anti-leakage, undersampling,
InceptionV3 training, evaluation, and reporting step runs end-to-end without
downloading 1.5 GB of archives during CI.

Uncompressed BMP files are written so SHA-256 checksums are bit-for-bit
identical across Linux, macOS, and Windows regardless of libjpeg/zlib versions.

Usage (from the project root):
    python scripts/make_demo_data.py [--out data/raw/demo] [--write-checksums]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import stat
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "config.yaml"
DEMO_CHECKSUMS = ROOT / "metadata" / "checksums-demo.sha256"

LOCATIONS = ["Hand", "Finger", "Arm", "Leg", "Torso", "Wrist", "Ankle", "Neck"]
SEXES = ["Female", "Male"]

SOURCE_PREFIX = {
    "SkinDis_SC": ("SC", "Scabies (SC)", "Scabies"),
    "SkinDis_EC": ("EC", "Eczema (EC)", "Eczema"),
    "SkinDis_CD": ("CD", "Contact Dermatitis (CD)", "Contact Dermatitis"),
    "SkinDis_AD": ("AD", "Atopic Dermatitis (AD)", "Atopic Dermatitis"),
    "SkinDis_SD": ("SD", "Seborrheic Dermatitis (SD)", "Seborrheic Dermatitis"),
    "SkinDis_TC": ("TC", "Tinea Corporis (TC)", "Tinea Corporis"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_writable_and_rmtree(path: Path) -> None:
    if not path.exists():
        return
    for root, dirs, files in os.walk(path):
        for name in dirs:
            os.chmod(Path(root) / name, stat.S_IRWXU)
        for name in files:
            os.chmod(Path(root) / name, stat.S_IRUSR | stat.S_IWUSR)
    shutil.rmtree(path)


def _synth_skin_image(rng: np.random.Generator, size: int, is_scabies: bool) -> Image.Image:
    """Create a deterministic synthetic RGB skin-like patch.

    Scabies images receive small reddish papule-like spots; non-scabies images
    receive smoother patchy tones. Both include Gaussian noise so the demo
    model trains on a non-degenerate binary task while staying fast.
    """
    base_skin = np.array([205.0, 165.0, 145.0]) + rng.uniform(-18.0, 18.0, size=3)
    img = np.broadcast_to(base_skin, (size, size, 3)).astype(np.float32).copy()
    img += rng.normal(0.0, 8.0, size=(size, size, 3)).astype(np.float32)

    yy, xx = np.ogrid[:size, :size]
    if is_scabies:
        n_spots = int(rng.integers(5, 11))
        for _ in range(n_spots):
            cy = int(rng.integers(10, size - 10))
            cx = int(rng.integers(10, size - 10))
            r = int(rng.integers(3, 8))
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
            img[mask, 0] = np.clip(img[mask, 0] + 45.0, 0, 255)
            img[mask, 1] = np.clip(img[mask, 1] - 45.0, 0, 255)
            img[mask, 2] = np.clip(img[mask, 2] - 40.0, 0, 255)
    else:
        n_patches = int(rng.integers(1, 3))
        for _ in range(n_patches):
            cy = int(rng.integers(16, size - 16))
            cx = int(rng.integers(16, size - 16))
            r = int(rng.integers(14, 26))
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
            delta = rng.uniform(-15.0, 15.0, size=3)
            img[mask] = np.clip(img[mask] + delta, 0, 255)

    arr = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def write_demo_dataset(out_dir: Path | None = None, write_checksums: bool = False) -> list[Path]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    demo_cfg = config["demo_data"]
    rng = np.random.default_rng(int(demo_cfg["seed"]))
    img_size = int(demo_cfg["image_size"])
    counts_cfg = demo_cfg["patients_per_source"]

    target_dir = (out_dir or (ROOT / "data" / "raw" / "demo")).resolve()
    _make_writable_and_rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    skin_rows: list[dict[str, object]] = []
    scab_rows: list[dict[str, object]] = []
    created_files: list[Path] = []

    scab_pat_num = 1
    healthy_pat_num = 201
    skin_pat_num = 1

    for src in config["sources"]:
        code = src["source_code"]
        label = src["label"]
        is_scabies = label == config["positive_label"]
        n_patients = int(counts_cfg[code]["patients"])
        imgs_per_pat = int(counts_cfg[code]["images_per_patient"])

        folder = target_dir / src["rel_dir"]
        folder.mkdir(parents=True, exist_ok=True)

        if src["dataset"] == "SCAB_original":
            for _ in range(n_patients):
                if is_scabies:
                    pat_id = f"PAT_{scab_pat_num:03d}"
                    scab_pat_num += 1
                    cls_name = "Scabies"
                else:
                    pat_id = f"PAT_{healthy_pat_num:03d}"
                    healthy_pat_num += 1
                    cls_name = "healthy"
                for k in range(1, imgs_per_pat + 1):
                    fname = f"{pat_id}_IMG_{k:03d}.bmp"
                    fpath = folder / fname
                    _synth_skin_image(rng, img_size, is_scabies).save(fpath, format="BMP")
                    created_files.append(fpath)
                    scab_rows.append(
                        {
                            "Image_ID": f"{pat_id}_IMG_{k:03d}",
                            "Patient_ID": pat_id,
                            "Class": cls_name,
                            "Age": int(rng.integers(10, 65)),
                            "Sex": SEXES[int(rng.integers(0, len(SEXES)))],
                        }
                    )
        else:
            prefix, folder_name, diagnosis = SOURCE_PREFIX[code]
            img_counter = 1
            for _ in range(n_patients):
                pat_id = f"P_{skin_pat_num:03d}"
                skin_pat_num += 1
                age = int(rng.integers(8, 70))
                sex = SEXES[int(rng.integers(0, len(SEXES)))]
                # Give patients 1-2 distinct lesion locations so patient+location
                # diversity undersampling exercises rank=1 and rank=2 branches.
                pat_locs = [
                    LOCATIONS[int(rng.integers(0, len(LOCATIONS)))],
                    LOCATIONS[int(rng.integers(0, len(LOCATIONS)))],
                ]
                for k in range(imgs_per_pat):
                    image_id = f"{prefix} ({img_counter})"
                    img_counter += 1
                    fpath = folder / f"{image_id}.bmp"
                    _synth_skin_image(rng, img_size, is_scabies).save(fpath, format="BMP")
                    created_files.append(fpath)
                    skin_rows.append(
                        {
                            "Folder_name": folder_name,
                            "Patient_id": pat_id,
                            "Image_id": image_id,
                            "Age": age,
                            "Sex": sex,
                            "Leision_location": pat_locs[k % len(pat_locs)],
                            "Diagnosis": diagnosis,
                        }
                    )

    # Write SkinDisNet metadata CSV (with UNIX LF newlines for cross-platform SHA-256)
    skin_meta_path = target_dir / config["metadata_files"]["skindisnet"]
    skin_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(skin_meta_path, "w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "Folder_name",
                "Patient_id",
                "Image_id",
                "Age",
                "Sex",
                "Leision_location",
                "Diagnosis",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(skin_rows)
    created_files.append(skin_meta_path)

    # Write SCAB metadata CSV
    scab_meta_path = target_dir / config["metadata_files"]["scab"]
    scab_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scab_meta_path, "w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["Image_ID", "Patient_ID", "Class", "Age", "Sex"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(scab_rows)
    created_files.append(scab_meta_path)

    created_files = sorted(created_files, key=lambda p: p.relative_to(ROOT).as_posix())
    if write_checksums:
        lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in created_files]
        DEMO_CHECKSUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return created_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "demo")
    parser.add_argument(
        "--write-checksums",
        action="store_true",
        help="Write metadata/checksums-demo.sha256 from the generated files.",
    )
    args = parser.parse_args()
    files = write_demo_dataset(out_dir=args.out, write_checksums=args.write_checksums)
    print(f"Generated {len(files)} synthetic demo files in {args.out}")


if __name__ == "__main__":
    main()
