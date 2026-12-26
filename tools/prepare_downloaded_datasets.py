#!/usr/bin/env python3
"""Prepare the locally downloaded datasets for MosaicTune-v2 configs.

This helper covers the transformations that are not provided by the upstream
MMSegmentation converters:

* LoveDA: keep Rural/Urban separate and split every 1024 tile into four 512
  tiles, using the ``<stem>_0..3.png`` convention.
* RescueNet: use the official validation split as the 449-image DG test set
  and map its 11 labels to the five classes shared with Potsdam.
* Potsdam-RescueNet: map the standard ISPRS labels to the five shared classes.
* CASID: unpack the processed archives into the directory
  names consumed by MosaicTune-v2.

Potsdam/Vaihingen standard tiling is intentionally left to the upstream
``mmsegmentation/tools/dataset_converters/{potsdam,vaihingen}.py`` scripts.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


LOVE_SPLITS = ("Train", "Val")
LOVE_DOMAINS = ("Rural", "Urban")

# RescueNet original IDs:
# 0 background, 1 water, 2..5 building damage, 6 vehicle,
# 7..8 road, 9 tree, 10 pool.
# CrossEarth shared IDs:
# 1 surface, 2 building, 3 tree, 4 car, 5 clutter.
RESCUENET_TO_SHARED = np.array([5, 5, 2, 2, 2, 2, 4, 1, 1, 3, 5],
                               dtype=np.uint8)

# Standard ISPRS IDs are 0 boundary, 1 surface, 2 building,
# 3 low vegetation, 4 tree, 5 car, 6 clutter. CrossEarth excludes low
# vegetation for the Potsdam-to-RescueNet benchmark.
POTSDAM_TO_SHARED = np.array([255, 1, 2, 255, 3, 4, 5], dtype=np.uint8)

CASID_ARCHIVE_TO_CONFIG = {
    "Sub": "SubMs",
    "Tem": "TemMs",
    "Tms": "TroMs",
    "Trf": "TroRf",
}


def atomic_save_image(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, destination)


def split_loveda_file(source: Path, destinations: list[Path]) -> None:
    if all(path.is_file() for path in destinations):
        return
    with Image.open(source) as image:
        if image.size != (1024, 1024):
            raise ValueError(f"Expected a 1024x1024 LoveDA tile: {source}")
        boxes = ((0, 0, 512, 512), (512, 0, 1024, 512),
                 (0, 512, 512, 1024), (512, 512, 1024, 1024))
        for destination, box in zip(destinations, boxes):
            if not destination.is_file():
                atomic_save_image(image.crop(box), destination)


def prepare_loveda(source_root: Path, output_root: Path, workers: int) -> None:
    jobs: list[tuple[Path, list[Path]]] = []
    for split in LOVE_SPLITS:
        split_name = split.lower()
        for domain in LOVE_DOMAINS:
            domain_name = domain.lower()
            for source_dir_name, output_dir_name in (("images_png", "img_dir"),
                                                      ("masks_png", "ann_dir")):
                source_dir = source_root / split / domain / source_dir_name
                if not source_dir.is_dir():
                    raise FileNotFoundError(source_dir)
                output_dir = output_root / domain_name / split_name / output_dir_name
                for source in sorted(source_dir.glob("*.png")):
                    destinations = [output_dir / f"{source.stem}_{index}.png"
                                    for index in range(4)]
                    jobs.append((source, destinations))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: split_loveda_file(*job), jobs))


def write_zip_member(zip_file: ZipFile, member: str, destination: Path) -> None:
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with zip_file.open(member) as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    os.replace(temporary, destination)


def remap_rescuenet_label(zip_file: ZipFile, member: str,
                          destination: Path) -> None:
    if destination.is_file():
        return
    with zip_file.open(member) as source, Image.open(source) as image:
        label = np.asarray(image)
    unique = np.unique(label)
    if unique.size and (unique.min() < 0 or unique.max() >= len(RESCUENET_TO_SHARED)):
        raise ValueError(f"Unexpected RescueNet IDs {unique.tolist()} in {member}")
    atomic_save_image(Image.fromarray(RESCUENET_TO_SHARED[label]), destination)


def prepare_rescuenet(archive: Path, output_root: Path, workers: int) -> None:
    # CrossEarth reports 449 target images, which corresponds to RescueNet's
    # official validation split rather than its 450-image challenge test split.
    with ZipFile(archive) as zip_file:
        image_members = sorted(
            info.filename for info in zip_file.infolist()
            if info.filename.startswith("val/val-org-img/")
            and info.filename.endswith(".jpg"))
        label_members = sorted(
            info.filename for info in zip_file.infolist()
            if info.filename.startswith("val/val-label-img/")
            and info.filename.endswith("_lab.png"))
        image_stems = {Path(name).stem for name in image_members}
        label_stems = {Path(name).stem.removesuffix("_lab") for name in label_members}
        if image_stems != label_stems or len(image_members) != 449:
            raise ValueError("RescueNet validation image/label pairing is not 449/449")

        image_output = output_root / "test" / "test-org-img"
        label_output = output_root / "test" / "test-label-img"
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(
                lambda name: write_zip_member(zip_file, name,
                                               image_output / Path(name).name),
                image_members))
        # ZipFile is not safe for concurrent reads of compressed members on all
        # supported Python versions, so labels are converted serially.
        for name in label_members:
            remap_rescuenet_label(zip_file, name, label_output / Path(name).name)


def relative_symlink(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(os.path.relpath(source, destination.parent),
                           target_is_directory=True)


def remap_potsdam_domain(source_root: Path, output_root: Path,
                         workers: int) -> None:
    source_images = source_root / "img_dir"
    source_labels = source_root / "ann_dir"
    if not source_images.is_dir() or not source_labels.is_dir():
        raise FileNotFoundError(f"Incomplete standard Potsdam data: {source_root}")
    if source_images.resolve() != (output_root / "img_dir").resolve():
        relative_symlink(source_images.resolve(), output_root / "img_dir")

    jobs: list[tuple[Path, Path]] = []
    for split in ("train", "val"):
        for source in sorted((source_labels / split).glob("*.png")):
            jobs.append((source, output_root / "ann_dir" / split / source.name))

    def convert(job: tuple[Path, Path]) -> None:
        source, destination = job
        if destination.is_file() and source.resolve() != destination.resolve():
            return
        with Image.open(source) as image:
            label = np.asarray(image)
        unique = np.unique(label)
        if unique.size and (unique.min() < 0 or unique.max() >= len(POTSDAM_TO_SHARED)):
            raise ValueError(f"Unexpected ISPRS IDs {unique.tolist()} in {source}")
        atomic_save_image(Image.fromarray(POTSDAM_TO_SHARED[label]), destination)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(convert, jobs))


def prepare_potsdam_rescue(rgb_root: Path, irrg_root: Path,
                           output_root: Path, workers: int) -> None:
    remap_potsdam_domain(rgb_root, output_root / "RGB", workers)
    remap_potsdam_domain(irrg_root, output_root / "IRRG", workers)


def safe_extract_zip(zip_file: ZipFile, destination: Path) -> None:
    """Extract a trusted dataset zip while still rejecting path traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    for info in zip_file.infolist():
        target = (destination / info.filename).resolve()
        if target != destination_resolved and destination_resolved not in target.parents:
            raise ValueError(f"Unsafe zip member: {info.filename}")
    zip_file.extractall(destination)


def nested_extract_root(nested: ZipFile, domain_root: Path,
                        split: str, kind: str) -> Path:
    first_components = {
        Path(info.filename).parts[0]
        for info in nested.infolist()
        if info.filename and not info.is_dir() and Path(info.filename).parts
    }
    if split in first_components:
        return domain_root
    if first_components & {"image", "label", "label_id"}:
        return domain_root / split
    return domain_root / split / kind


def prepare_casid(archives_root: Path, output_root: Path,
                  temporary_root: Path,
                  domains: list[str] | None = None) -> None:
    """Unpack official CrossEarth CASID zips and apply config aliases."""
    temporary_root.mkdir(parents=True, exist_ok=True)
    selected = domains or list(CASID_ARCHIVE_TO_CONFIG)
    for archive_name in selected:
        config_name = CASID_ARCHIVE_TO_CONFIG[archive_name]
        archive = archives_root / f"{archive_name}.zip"
        if not archive.is_file():
            raise FileNotFoundError(archive)
        domain_root = output_root / config_name
        with ZipFile(archive) as outer:
            nested_members = [
                info for info in outer.infolist()
                if (not info.is_dir() and info.filename.endswith(".zip")
                    and Path(info.filename).stem in {"image", "label"})
            ]
            if not nested_members:
                raise ValueError(f"No image/label archives found in {archive}")
            for member in nested_members:
                parts = Path(member.filename).parts
                if len(parts) < 3 or parts[-2] not in {"all_train", "all_test"}:
                    raise ValueError(f"Unexpected CASID member: {member.filename}")
                split = parts[-2]
                kind = Path(member.filename).stem
                marker = domain_root / split / f".{kind}.complete"
                if marker.is_file():
                    continue
                with tempfile.NamedTemporaryFile(
                        prefix=f"{archive_name}-{split}-{kind}-",
                        suffix=".zip", dir=temporary_root,
                        delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    with outer.open(member) as source:
                        shutil.copyfileobj(source, temporary,
                                           length=16 * 1024 * 1024)
                try:
                    with ZipFile(temporary_path) as nested:
                        extraction_root = nested_extract_root(
                            nested, domain_root, split, kind)
                        safe_extract_zip(nested, extraction_root)
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.touch()
                finally:
                    temporary_path.unlink(missing_ok=True)

        # The downloaded CASID packages use ``label_id`` for test masks while
        # three MosaicTune-v2 configs refer to the same folder as ``label``.
        test_root = domain_root / "all_test"
        label_id = test_root / "label_id"
        if label_id.is_dir() and config_name != "TroMs":
            relative_symlink(label_id.resolve(), test_root / "label")


def prepare_temperate_test_images(raw_root: Path, labels_root: Path,
                                  output_root: Path, workers: int) -> None:
    """Restore the test images omitted from CrossEarth's Tem.zip package."""
    prefix_map = {
        "Shanxi_Lvliang": "17-山西-吕梁市",
        "Hebei_ZhangjiakouNorthwest": "18-河北－张家口市西北",
    }
    raw_images = list(raw_root.rglob("*.TIF"))
    by_raw_stem = {path.stem: path for path in raw_images}
    label_pattern = re.compile(
        r"^(?P<source>.+)-H(?P<row>\d+)-W(?P<column>\d+)-label\.png$")
    jobs: dict[Path, list[tuple[Path, int, int]]] = defaultdict(list)
    labels = sorted(labels_root.glob("*-label.png"))
    if len(labels) != 2075:
        raise ValueError(f"Expected 2075 Tem test labels, found {len(labels)}")
    for label in labels:
        match = label_pattern.match(label.name)
        if match is None:
            raise ValueError(f"Unexpected Tem label name: {label.name}")
        source_stem = match.group("source")
        for english_prefix, raw_prefix in prefix_map.items():
            if source_stem.startswith(english_prefix):
                index = source_stem.removeprefix(english_prefix)
                if not index.isdigit():
                    raise ValueError(f"Missing source index in {label.name}")
                raw_stem = f"{raw_prefix}{int(index)}"
                break
        else:
            raise ValueError(f"Unknown Tem source prefix in {label.name}")
        source = by_raw_stem.get(raw_stem)
        if source is None:
            raise FileNotFoundError(f"No raw image for {raw_stem}")
        destination = output_root / label.name.removesuffix("-label.png")
        destination = destination.with_suffix(".png")
        jobs[source].append((destination, int(match.group("column")),
                             int(match.group("row"))))

    def convert_source(job: tuple[Path, list[tuple[Path, int, int]]]) -> None:
        source, patches = job
        with Image.open(source) as image:
            if image.size != (5000, 5000):
                raise ValueError(f"Expected a 5000x5000 CASID tile: {source}")
            for destination, left, upper in patches:
                if destination.is_file():
                    continue
                crop = image.crop((left, upper, left + 1024, upper + 1024))
                if crop.size != (1024, 1024):
                    raise ValueError(f"Out-of-bounds crop for {destination}")
                atomic_save_image(crop, destination)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(convert_source, jobs.items()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    loveda = subparsers.add_parser("loveda")
    loveda.add_argument("--source", type=Path, required=True)
    loveda.add_argument("--output", type=Path, required=True)
    loveda.add_argument("--workers", type=int, default=8)

    rescue = subparsers.add_parser("rescuenet")
    rescue.add_argument("--archive", type=Path, required=True)
    rescue.add_argument("--output", type=Path, required=True)
    rescue.add_argument("--workers", type=int, default=4)

    potsdam = subparsers.add_parser("potsdam-rescue")
    potsdam.add_argument("--potsdam-rgb", type=Path, required=True)
    potsdam.add_argument("--potsdam-irrg", type=Path, required=True)
    potsdam.add_argument("--output", type=Path, required=True)
    potsdam.add_argument("--workers", type=int, default=8)

    casid = subparsers.add_parser("casid")
    casid.add_argument("--archives", type=Path, required=True)
    casid.add_argument("--output", type=Path, required=True)
    casid.add_argument("--temporary-root", type=Path, required=True)
    casid.add_argument(
        "--domains", nargs="+", choices=tuple(CASID_ARCHIVE_TO_CONFIG))

    tem_images = subparsers.add_parser("casid-tem-images")
    tem_images.add_argument("--raw-root", type=Path, required=True)
    tem_images.add_argument("--labels", type=Path, required=True)
    tem_images.add_argument("--output", type=Path, required=True)
    tem_images.add_argument("--workers", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "loveda":
        prepare_loveda(args.source, args.output, args.workers)
    elif args.command == "rescuenet":
        prepare_rescuenet(args.archive, args.output, args.workers)
    elif args.command == "potsdam-rescue":
        prepare_potsdam_rescue(args.potsdam_rgb, args.potsdam_irrg,
                               args.output, args.workers)
    elif args.command == "casid":
        prepare_casid(args.archives, args.output, args.temporary_root,
                      args.domains)
    else:
        prepare_temperate_test_images(args.raw_root, args.labels,
                                      args.output, args.workers)


if __name__ == "__main__":
    main()
