"""Fetch, extract, checksum-verify, and write-protect raw input data.

Modes
-----
demo (default)
    Generates the deterministic synthetic dataset in `data/raw/demo/` if
    missing or modified, verifies every file against
    `metadata/checksums-demo.sha256`, and marks files read-only.
full
    Downloads the two public Mendeley Data datasets (`SkinDisNet v2` and
    `A Benchmark Image Dataset for Scabies Detection_2.0`) into
    `data/raw/full/archives/` (or copies verified archives from
    `--local-archive-dir`), verifies SHA-256 checksums against
    `metadata/checksums-full.sha256`, selectively extracts only the images and
    metadata needed by the pipeline (`SkinDisNet_2/Preprocessed/`,
    `SkinDisNet_2/SkinDisNet_Metadata.csv`, and `SCAB_original/`), and marks
    raw files read-only.

Usage (from the project root):
    python scripts/get_data.py [demo|full] [--verify-only] [--local-archive-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path

from make_demo_data import write_demo_dataset

ROOT = Path(__file__).resolve().parent.parent
SOURCES_TSV = ROOT / "metadata" / "sources.tsv"
CHECKSUMS = {
    "demo": ROOT / "metadata" / "checksums-demo.sha256",
    "full": ROOT / "metadata" / "checksums-full.sha256",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_checksums(checksum_file: Path) -> dict[str, str]:
    if not checksum_file.is_file():
        sys.exit(f"Checksum file not found: {checksum_file}")
    pairs: dict[str, str] = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel_path = line.split(maxsplit=1)
        pairs[rel_path.strip().lstrip("*")] = digest.strip()
    if not pairs:
        sys.exit(f"Checksum file is empty or contains no entries: {checksum_file}")
    return pairs


def read_sources() -> dict[str, dict[str, str]]:
    with open(SOURCES_TSV, encoding="utf-8") as fh:
        return {row["files"]: row for row in csv.DictReader(fh, delimiter="\t")}


def make_writable(path: Path) -> None:
    if path.exists():
        os.chmod(path, path.stat().st_mode | stat.S_IWUSR)


def make_readonly(path: Path) -> None:
    if path.exists() and path.is_file():
        os.chmod(path, path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def find_problems(expected: dict[str, str]) -> list[tuple[str, str]]:
    bad: list[tuple[str, str]] = []
    for rel_path, expected_hash in expected.items():
        path = ROOT / rel_path
        if not path.exists():
            bad.append((rel_path, "missing"))
        elif sha256(path) != expected_hash:
            bad.append((rel_path, "checksum differs"))
    return bad


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    make_writable(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.relative_to(ROOT)} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/scabies-repro"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and done % (50 << 20) < (1 << 20):
                print(f"  {done / (1 << 20):.0f} / {total / (1 << 20):.0f} MB", flush=True)
    tmp.replace(dest)


def extract_full_archives() -> None:
    """Extract only the files used by the pipeline from the verified archives."""
    full_dir = ROOT / "data" / "raw" / "full"
    skin_zip = full_dir / "archives" / "SkinDisNet_2.zip"
    scab_zip = full_dir / "archives" / "SCAB_original.zip"

    skin_target = full_dir / "SkinDisNet_2"
    skin_marker = skin_target / "SkinDisNet_Metadata.csv"
    if not skin_marker.exists():
        print("Extracting SkinDisNet_2/Preprocessed/ and SkinDisNet_Metadata.csv ...")
        skin_target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(skin_zip) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if name.startswith("Preprocessed/") or name == "SkinDisNet_Metadata.csv":
                    out_path = skin_target / name
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    make_writable(out_path)
                    with zf.open(info) as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    make_readonly(out_path)

    scab_scabies_dir = full_dir / "SCAB_original" / "Scabies"
    if not scab_scabies_dir.exists() or not any(scab_scabies_dir.iterdir()):
        print("Extracting SCAB_original/ ...")
        with zipfile.ZipFile(scab_zip) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if info.filename.startswith("SCAB_original/"):
                    out_path = full_dir / info.filename
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    make_writable(out_path)
                    with zf.open(info) as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    make_readonly(out_path)


def run_demo(verify_only: bool) -> None:
    expected = read_checksums(CHECKSUMS["demo"])
    bad = find_problems(expected)
    if bad and not verify_only:
        write_demo_dataset(out_dir=ROOT / "data" / "raw" / "demo", write_checksums=False)
        bad = find_problems(expected)
    for rel_path, problem in bad:
        print(f"FAILED {rel_path}: {problem}")
    if bad:
        sys.exit(f"{len(bad)} of {len(expected)} demo files are missing or changed")
    for rel_path in expected:
        make_readonly(ROOT / rel_path)
    print(f"OK: all {len(expected)} demo data files present, SHA-256 verified, read-only")


def run_full(verify_only: bool, local_archive_dir: Path | None) -> None:
    expected = read_checksums(CHECKSUMS["full"])
    sources = read_sources()
    bad = find_problems(expected)

    if bad and not verify_only:
        for rel_path, _ in bad:
            dest = ROOT / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            copied = False
            if local_archive_dir is not None:
                candidate = local_archive_dir / dest.name
                if candidate.is_file():
                    print(f"Copying {dest.name} from {local_archive_dir} ...")
                    make_writable(dest)
                    shutil.copy2(candidate, dest)
                    copied = True
            if not copied:
                src_info = sources.get(rel_path)
                if not src_info or not src_info["download_url"].startswith("http"):
                    sys.exit(f"No download URL recorded in metadata/sources.tsv for {rel_path}")
                download_file(src_info["download_url"], dest)
        bad = find_problems(expected)

    for rel_path, problem in bad:
        print(f"FAILED {rel_path}: {problem}")
    if bad:
        sys.exit(
            f"{len(bad)} of {len(expected)} full data files are missing or failed SHA-256 verification"
        )

    for rel_path in expected:
        make_readonly(ROOT / rel_path)

    if not verify_only:
        extract_full_archives()
    print(f"OK: all {len(expected)} full source files SHA-256 verified and extracted read-only")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", nargs="?", default="demo", choices=["demo", "full"])
    parser.add_argument("--verify-only", action="store_true", help="Only verify checksums")
    parser.add_argument(
        "--local-archive-dir",
        type=Path,
        default=None,
        help="Optional directory holding pre-downloaded SkinDisNet_2.zip / SCAB_original.zip",
    )
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args.verify_only)
    else:
        run_full(args.verify_only, args.local_archive_dir)


if __name__ == "__main__":
    main()
