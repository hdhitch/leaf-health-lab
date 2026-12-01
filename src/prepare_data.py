"""Download a small practice set, or extract the selected images from the full archive."""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from .build_manifest import BASE

RAW = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"


def download(url, target):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urlopen(url, timeout=90) as source, partial.open("wb") as dest:
        shutil.copyfileobj(source, dest, length=1024 * 1024)
    partial.replace(target)


def archive_path(target):
    return f"raw/color/{target.parent.name}/{target.name}"


def fetch_one(path):
    target = Path(path)
    download(f"{RAW}/{quote(archive_path(target))}", target)


def prepare(quick, archive):
    data = pd.read_csv("data/manifest.csv")
    if quick:
        # Fixed rows ensure all teammates practice on the same 72 photos.
        data = data.groupby(["split", "label"], group_keys=False).sample(n=4, random_state=42)
    missing = [path for path in data.path if not Path(path).is_file()]
    if not missing:
        print("All selected photos are present.")
    elif archive is None and quick:
        with ThreadPoolExecutor(max_workers=6) as workers:
            list(workers.map(fetch_one, missing))
    else:
        if archive is None:
            archive = Path("data/cache/data.zip")
            print("Downloading the 2.18 GB PlantVillage archive on the first full run.", flush=True)
            download(f"{BASE}/data.zip?download=true", archive)
        with ZipFile(archive) as images:
            for path in missing:
                target = Path(path)
                if target.is_file():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".part")
                with images.open(archive_path(target)) as source, partial.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                partial.replace(target)
    if quick:
        data.sort_values("path").to_csv("data/quick.csv", index=False)
    print(f"Ready: {len(data)} images.")
    print(pd.crosstab(data.label, data.split))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Prepare four real photos per class per split.")
    parser.add_argument("--archive", type=Path, help="Use an existing PlantVillage data.zip.")
    args = parser.parse_args()
    prepare(args.quick, args.archive)
