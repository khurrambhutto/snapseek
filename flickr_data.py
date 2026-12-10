"""Karpathy Flickr30k splits and reusable image decoding."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


SPLITS = ("train", "val", "test")
IMAGE_SIZE = 224


def load_splits(annotations: Path):
    if annotations.suffix.lower() == ".zip":
        with ZipFile(annotations) as archive:
            with archive.open("dataset_flickr30k.json") as file:
                data = json.load(file)
    else:
        data = json.loads(annotations.read_text())

    splits = {name: [] for name in SPLITS}
    seen = set()
    for image in data["images"]:
        filename = image["filename"]
        captions = tuple(sentence["raw"].strip() for sentence in image["sentences"])
        if filename in seen or len(captions) != 5 or not all(captions):
            raise ValueError(f"Invalid split record for {filename}")
        seen.add(filename)
        splits[image["split"]].append((filename, captions))
    if not all(splits.values()):
        raise ValueError("Each split must contain photos")
    return splits


def archive_lookup(archive: ZipFile):
    return {
        Path(info.filename).name: info for info in archive.infolist()
        if info.filename.lower().endswith((".jpg", ".jpeg", ".png"))
        and not info.filename.startswith("__MACOSX/")
    }


@contextmanager
def open_images(source: Path):
    if source.is_dir():
        entries = {}
        for path in sorted(source.rglob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file():
                entries.setdefault(path.name, path)
        yield entries, lambda path: path.open("rb")
    else:
        with ZipFile(source) as archive:
            yield archive_lookup(archive), archive.open


def prepare_images(source: Path, splits: dict, directory: Path) -> dict[str, Path]:
    """Cache resized RGB pixels once without storing the whole dataset in RAM."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    with open_images(source) as (entries, open_photo):
        for name, records in splits.items():
            digest = sha256()
            for filename, _ in records:
                digest.update(filename.encode())
                entry = entries[filename]
                if isinstance(entry, Path):
                    details = entry.stat()
                    digest.update(f"{details.st_size}:{details.st_mtime_ns}".encode())
                else:
                    digest.update(entry.CRC.to_bytes(4, "little"))
            output = directory / f"{name}-{IMAGE_SIZE}-{digest.hexdigest()[:16]}.npy"
            paths[name] = output
            if output.exists():
                print(f"{name}: reusing {len(records):,} prepared photos", flush=True)
                continue
            temp = output.with_suffix(".partial.npy")
            pixels = np.lib.format.open_memmap(
                temp, mode="w+", dtype=np.uint8, shape=(len(records), IMAGE_SIZE, IMAGE_SIZE, 3),
            )
            for i, (filename, _) in enumerate(records):
                with open_photo(entries[filename]) as file, Image.open(file) as photo:
                    pixels[i] = np.asarray(photo.convert("RGB").resize(
                        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR,
                    ))
                if (i + 1) % 5000 == 0:
                    print(f"{name}: prepared {i + 1:,} of {len(records):,} photos", flush=True)
            pixels.flush()
            del pixels
            temp.replace(output)
            print(f"{name}: prepared {len(records):,} photos", flush=True)
    return paths


class CachedInputs(Dataset):
    def __init__(self, path: Path):
        self.pixels = np.load(path, mmap_mode="r")

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, index):
        return index, torch.from_numpy(self.pixels[index].copy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare_images(args.images, load_splits(args.annotations), args.out)


if __name__ == "__main__":
    main()
