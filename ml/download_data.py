"""
Download and verify the TrashNet dataset (MIT license).

Primary source: Hugging Face dataset repo `garythung/trashnet` (`dataset-resized.zip`).
Fallback source: GitHub repo `garythung/trashnet` (`data/dataset-resized.zip`).
Also creates empty `data/own_photos/<class>/` directories for user-provided real photos.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import zipfile

import requests
from tqdm import tqdm

# Allow running directly as `python ml/download_data.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.preprocess import CLASSES

HF_URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
GITHUB_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"

EXPECTED_COUNTS = {
    "cardboard": 403,
    "glass": 501,
    "metal": 410,
    "paper": 594,
    "plastic": 482,
    "trash": 137,
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream-download a file with a progress bar into a temporary file then rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp_path.open("wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    tmp_path.replace(dest)


def ensure_own_photos_dirs(own_photos_dir: Path) -> None:
    """Create empty class folders in data/own_photos/<class>/ if missing."""
    for cls_name in CLASSES:
        cls_dir = own_photos_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)


def extract_trashnet(zip_path: Path, raw_dir: Path) -> None:
    """Extract dataset-resized.zip so classes sit directly under data/raw/<class>/."""
    staging_dir = raw_dir.parent / "_extract_tmp"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(staging_dir)

    # Locate the directory containing the 6 class folders (usually staging/dataset-resized).
    source_root = None
    for candidate in [staging_dir, *staging_dir.iterdir()]:
        if candidate.is_dir() and all((candidate / c).is_dir() for c in CLASSES):
            source_root = candidate
            break

    if source_root is None:
        raise RuntimeError(
            f"Could not find expected class folders {CLASSES} inside {zip_path}."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    for cls_name in CLASSES:
        target_cls = raw_dir / cls_name
        if target_cls.exists():
            shutil.rmtree(target_cls)
        shutil.move(str(source_root / cls_name), str(target_cls))

    shutil.rmtree(staging_dir)


def count_images(raw_dir: Path) -> dict[str, int]:
    """Count valid image files in each class folder."""
    counts: dict[str, int] = {}
    for cls_name in CLASSES:
        cls_dir = raw_dir / cls_name
        if not cls_dir.is_dir():
            counts[cls_name] = 0
            continue
        files = [
            p
            for p in cls_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTS
        ]
        counts[cls_name] = len(files)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify TrashNet dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if data/raw already exists.",
    )
    args = parser.parse_args()

    data_dir = REPO_ROOT / "data"
    raw_dir = data_dir / "raw"
    zip_path = data_dir / "dataset-resized.zip"
    own_photos_dir = data_dir / "own_photos"

    ensure_own_photos_dirs(own_photos_dir)

    existing_counts = count_images(raw_dir)
    if not args.force and sum(existing_counts.values()) == sum(EXPECTED_COUNTS.values()):
        print("TrashNet already present in data/raw. Skipping download.")
    else:
        if args.force or not zip_path.exists():
            try:
                print(f"Downloading TrashNet from Hugging Face: {HF_URL}")
                download_file(HF_URL, zip_path)
            except Exception as hf_err:
                print(f"Hugging Face download failed ({hf_err}). Trying GitHub fallback...")
                download_file(GITHUB_URL, zip_path)

        print(f"Extracting {zip_path} into {raw_dir}...")
        extract_trashnet(zip_path, raw_dir)

    counts = count_images(raw_dir)
    total = sum(counts.values())
    print("\n=== Verified TrashNet Class Counts ===")
    for cls_name in CLASSES:
        expected = EXPECTED_COUNTS[cls_name]
        actual = counts[cls_name]
        status = "OK" if actual == expected else f"DIFF (expected {expected})"
        print(f"  {cls_name:10s}: {actual:4d}  [{status}]")
    print(f"  {'TOTAL':10s}: {total:4d}  (expected {sum(EXPECTED_COUNTS.values())})")


if __name__ == "__main__":
    main()
