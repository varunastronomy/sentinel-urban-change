"""Fetch and prepare the three checksum-pinned OSCD archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
from PIL import Image
import requests

ROOT = "https://huggingface.co/datasets/hkristen/oscd/resolve/4958d786c1389ede1511d91a6ecf1a75c4074933/"
ARCHIVES = {
    "Images": "940b87887511058a933e67cd6d0e43e2eb825a55d8e79a50983dee7f23003656",
    "Train Labels": "89fb54cd12ad0dbea6c447528139dec305b865294215434bf6dd170fb8fd3ca5",
    "Test Labels": "2e195eaa1b788b99fa93ea8073e3780bc0b763000b0c49dbf70548acf1e5d67d",
}
BANDS = ("B04", "B03", "B02", "B08")
VALIDATION = ("cupertino", "rennes", "saclay_e")


def fetch(folder, name):
    filename = f"Onera Satellite Change Detection dataset - {name}.zip"
    dest = folder / filename
    digest = hashlib.sha256()
    if dest.exists():
        with dest.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() == ARCHIVES[name]:
            print(f"Verified cached {name}", flush=True)
            return dest
    digest = hashlib.sha256()
    stage = dest.with_suffix(".partial")
    with requests.get(ROOT + quote(filename), stream=True, timeout=(12, 90)) as response:
        response.raise_for_status()
        print(f"Fetching {name} · {response.headers.get('Content-Length', 'unknown')} bytes", flush=True)
        with stage.open("wb") as stream:
            for block in response.iter_content(chunk_size=1 << 20):
                stream.write(block)
                digest.update(block)
    if digest.hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Checksum failure for {filename}")
    stage.replace(dest)
    print(f"Verified {name}", flush=True)
    return dest


def read_image(archive, filename):
    with Image.open(io.BytesIO(archive.read(filename))) as image:
        return np.asarray(image).copy()


def load_split(archive, kind):
    results = {}
    for entry in archive.namelist():
        path = PurePosixPath(entry)
        if len(path.parts) < 3:
            continue
        city = path.name.removesuffix("-cm.tif")
        if city != path.name and city in path.parts[:-1]:
            if city in results:
                raise ValueError(f"Ambiguous label for {city}")
            results[city] = (kind, entry)
    return results


def prepare(archive_dir, data_dir):
    image_path, train_path, test_path = [
        archive_dir / f"Onera Satellite Change Detection dataset - {name}.zip" for name in ARCHIVES
    ]
    data_dir.mkdir(exist_ok=True, parents=True)
    with ZipFile(image_path) as images, ZipFile(train_path) as training, ZipFile(test_path) as testing:
        train, test = load_split(training, "train"), load_split(testing, "test")
        if len(train) != 14 or len(test) != 10 or train.keys() & test.keys() or not set(VALIDATION) <= train.keys():
            raise ValueError("Unexpected official OSCD train/test membership.")
        pairs = {}
        dates = {}
        for entry in images.namelist():
            path = PurePosixPath(entry)
            parts = path.parts
            if len(parts) >= 2 and path.name == "dates.txt":
                dates[parts[-2]] = re.findall(r"\d{8}", images.read(entry).decode("utf-8", "replace"))
            if len(parts) >= 3 and path.suffix.lower() == ".tif":
                city, folder = parts[-3:-1]
                if folder not in ("imgs_1_rect", "imgs_2_rect"):
                    continue
                tag = re.search(r"(B0[2348])(?=[^A-Z0-9]|$)", path.stem.upper())
                if tag:
                    key = city, folder, tag[1]
                    if key in pairs:
                        raise ValueError(f"Ambiguous image band {key}")
                    pairs[key] = entry

        records = []
        for city, (split, mask_path) in sorted({**train, **test}.items()):
            src = training if split == "train" else testing
            raw = read_image(src, mask_path)
            if raw.ndim != 2 or not np.isin(raw, [1, 2]).all():
                raise ValueError(f"Unexpected mask encoding for {city}: {np.unique(raw).tolist()}")
            pixels = np.stack([
                [read_image(images, pairs[city, frame, band]) for band in BANDS]
                for frame in ("imgs_1_rect", "imgs_2_rect")
            ])
            if pixels.shape != (2, len(BANDS), *raw.shape):
                raise ValueError(f"Image and label grids differ for {city}")
            valid = (pixels != 0).any(axis=1).all(axis=0)
            labels = (raw == 2).astype(np.int8)
            labels[~valid] = -1
            stage = data_dir / f"{city}.partial.npz"
            np.savez_compressed(stage, imagery=pixels.astype(np.uint16), labels=labels)
            stage.replace(data_dir / f"{city}.npz")
            part = "val" if city in VALIDATION else split
            records.append({"city": city, "split": part, "dates": dates.get(city, []),
                            "shape": list(labels.shape), "valid": int(valid.sum()),
                            "change": int((labels == 1).sum())})
            print(f"{city:16} {part:5} · {labels.shape[1]}×{labels.shape[0]} pixels", flush=True)
    (data_dir / "manifest.json").write_text(json.dumps(
        {"archive_sha256": ARCHIVES, "bands": BANDS, "cities": records}, indent=2
    ) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/archives"))
    parser.add_argument("--out", type=Path, default=Path("data/oscd"))
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    args.archives.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda name: fetch(args.archives, name), ARCHIVES))
    if not args.download_only:
        prepare(args.archives, args.out)


if __name__ == "__main__":
    main()
