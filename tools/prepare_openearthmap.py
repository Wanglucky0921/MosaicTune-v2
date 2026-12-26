#!/usr/bin/env python
"""Safely extract and prepare a reproducible, geographically held-out OEM dataset.

The downloaded archive is never changed. Generated files live under extracted/
and processed/ below --root. No model training is performed by this program.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import zipfile


REPO = Path(__file__).resolve().parents[1]
CLASSES = ('bareland', 'rangeland', 'developed_space', 'road', 'tree',
           'water', 'agricultural_land', 'building')


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def frozen_text(path: Path, value: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != value:
        raise RuntimeError(f'Refusing to change a frozen artifact: {path}')
    if not path.exists():
        temporary = path.with_name(path.name + '.partial')
        temporary.write_text(value)
        temporary.replace(path)


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n'
    frozen_text(path, text)


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def extract_archive(root: Path) -> Path:
    archive = root / 'raw/OpenEarthMap.tar.gz'
    output = root / 'extracted'
    marker = output / 'extraction_complete.json'
    identity = dict(size=archive.stat().st_size, mtime_ns=archive.stat().st_mtime_ns)
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['archive_identity'] != identity:
            raise RuntimeError('The archive changed after extraction; use a new root.')
        print('Reusing completed extraction.', flush=True)
        return output
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    count = total_bytes = 0
    with archive.open('rb') as stream:
        reader = HashingReader(stream)
        with tarfile.open(fileobj=reader, mode='r|gz') as tar:
            for member in tar:
                name = PurePosixPath(member.name)
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError(f'Unsafe archive path: {member.name}')
                destination = output.joinpath(*name.parts)
                if not destination.resolve().is_relative_to(output.resolve()):
                    raise ValueError(f'Archive path escapes destination: {member.name}')
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ValueError(f'Non-regular archive member: {member.name}')
                total_bytes += member.size
                if total_bytes > 100 * 2**30:
                    raise ValueError('Archive exceeds the 100 GiB extraction limit')
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if not destination.is_file() or destination.stat().st_size != member.size:
                        raise RuntimeError(f'Existing extraction has a different size: {destination}')
                else:
                    temporary = destination.with_name(destination.name + '.partial')
                    with tar.extractfile(member) as source, temporary.open('wb') as target:
                        shutil.copyfileobj(source, target, length=2**20)
                    if temporary.stat().st_size != member.size:
                        raise RuntimeError(f'Incomplete extraction: {member.name}')
                    temporary.replace(destination)
                count += 1
                if count <= 5 or count % 100 == 0:
                    print(f'Extracted {count} files, {total_bytes / 2**30:.2f} GiB; '
                          f'{member.name}; elapsed={time.monotonic() - started:.1f}s', flush=True)
        # Include gzip footer / any tar trailing bytes in the archive fingerprint.
        while reader.read(2**20):
            pass
    write_json(marker, dict(archive_identity=identity, archive_sha256=reader.digest.hexdigest(),
                            files=count, uncompressed_bytes=total_bytes))
    print(f'Extraction complete: {count} files.', flush=True)
    return output


def expand_nested_zip(extracted: Path) -> Path:
    """The ModelScope download wraps the original 9 GB ZIP in a tar.gz."""
    archives = sorted(extracted.rglob('*.zip'))
    if len(archives) != 1:
        raise ValueError(f'Expected one nested OEM ZIP, found: {archives}')
    archive = archives[0]
    output = extracted / 'dataset'
    marker = extracted / 'nested_zip_complete.json'
    identity = dict(size=archive.stat().st_size, mtime_ns=archive.stat().st_mtime_ns)
    if marker.exists():
        if json.loads(marker.read_text())['archive_identity'] != identity:
            raise RuntimeError('Nested ZIP changed; use a new extraction directory.')
        return output
    started = time.monotonic()
    count = total_bytes = 0
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or '..' in name.parts:
                raise ValueError(f'Unsafe ZIP path: {member.filename}')
            destination = output.joinpath(*name.parts)
            if not destination.resolve().is_relative_to(output.resolve()):
                raise ValueError(f'ZIP path escapes destination: {member.filename}')
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f'ZIP symlink is not allowed: {member.filename}')
            total_bytes += member.file_size
            if total_bytes > 100 * 2**30:
                raise ValueError('ZIP exceeds the 100 GiB extraction limit')
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if not destination.is_file() or destination.stat().st_size != member.file_size:
                    raise RuntimeError(f'Existing ZIP extraction differs: {destination}')
            else:
                temporary = destination.with_name(destination.name + '.partial')
                # ZipExtFile checks the CRC when its stream reaches EOF.
                with zipped.open(member) as source, temporary.open('wb') as target:
                    shutil.copyfileobj(source, target, length=2**20)
                if temporary.stat().st_size != member.file_size:
                    raise RuntimeError(f'Incomplete ZIP extraction: {member.filename}')
                temporary.replace(destination)
            count += 1
            if count <= 5 or count % 500 == 0:
                print(f'Unzipped {count} files, {total_bytes / 2**30:.2f} GiB; '
                      f'{member.filename}; elapsed={time.monotonic() - started:.1f}s', flush=True)
    write_json(marker, dict(archive_identity=identity, files=count,
                            uncompressed_bytes=total_bytes))
    return output


def image_metadata(path: Path):
    """Read TIFF headers, not mask pixels, before choosing domains."""
    import numpy as np
    import tifffile
    from PIL import Image

    if path.suffix.lower() not in ('.tif', '.tiff'):
        with Image.open(path) as image:
            if image.mode != 'RGB':
                raise ValueError(f'Expected RGB image: {path}/{image.mode}')
            return dict(width=image.width, height=image.height, dtype='uint8', geo=None)
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        if page.samplesperpixel != 3 or np.dtype(page.dtype) != np.dtype('uint8'):
            raise ValueError(f'Expected uint8 RGB TIFF: {path}/{page.shape}/{page.dtype}')
        width, height = int(page.imagewidth), int(page.imagelength)
        tags = page.tags
        geo = None
        if 33550 in tags and 33922 in tags and 34735 in tags:
            scale, tie, keys = tags[33550].value, tags[33922].value, tags[34735].value
            crs = None
            for offset in range(4, len(keys), 4):
                key, location, count, value = keys[offset:offset + 4]
                if key == 3072 and location == 0 and value != 32767:
                    crs = f'EPSG:{value}'
            if crs is None:
                for offset in range(4, len(keys), 4):
                    key, location, count, value = keys[offset:offset + 4]
                    if key == 2048 and location == 0 and value != 32767:
                        crs = f'EPSG:{value}'
            if crs:
                x0 = float(tie[3] - tie[0] * scale[0])
                y0 = float(tie[4] + tie[1] * scale[1])
                geo = dict(crs=crs, bounds=[x0, y0 - height * float(scale[1]),
                                           x0 + width * float(scale[0]), y0],
                           pixel_scale=[float(scale[0]), float(scale[1])])
        return dict(width=width, height=height, dtype='uint8', geo=geo)


def inventory_dataset(dataset: Path):
    split_paths = {}
    for split in ('train', 'val', 'test'):
        candidates = sorted(dataset.rglob(f'{split}.txt'))
        if len(candidates) != 1:
            raise ValueError(f'Expected one official {split}.txt, found {candidates}')
        split_paths[split] = candidates[0]
    lists = {key: {Path(line.strip()).stem for line in path.read_text().splitlines()
                   if line.strip()} for key, path in split_paths.items()}
    for a in lists:
        for b in lists:
            if a != b and lists[a] & lists[b]:
                raise ValueError(f'Official split overlap: {a}/{b}')
    images = [path for path in dataset.rglob('*')
              if path.is_file() and path.parent.name == 'images'
              and path.suffix.lower() in ('.tif', '.tiff', '.png', '.jpg', '.jpeg')]
    lookup = {}
    for path in sorted(images):
        if path.stem in lookup:
            raise ValueError(f'Duplicate OEM image id: {path.stem}')
        lookup[path.stem] = path
    rows, excluded = [], []
    # Official Test is excluded, even if a third-party package contains masks.
    for split in ('train', 'val'):
        for stem in sorted(lists[split]):
            if stem not in lookup:
                excluded.append(dict(id=stem, original_split=split, reason='missing_rgb_image'))
                continue
            image = lookup[stem]
            masks = list((image.parent.parent / 'labels').glob(stem + '.*'))
            if len(masks) != 1:
                excluded.append(dict(id=stem, original_split=split, reason='missing_or_ambiguous_mask'))
                continue
            region = image.parent.parent.name
            metadata = image_metadata(image)
            rows.append(dict(id=stem, region=region, original_split=split,
                             raw_image=str(image.relative_to(dataset)),
                             raw_mask=str(masks[0].relative_to(dataset)), **metadata))
    if not rows:
        raise ValueError('No labeled official Train/Val image pairs found')
    report = dict(official_list_counts={k: len(v) for k, v in lists.items()},
                  official_list_sha256={k: digest(v.read_text()) for k, v in split_paths.items()},
                  available_rgb_images=len(lookup), available_train_val_pairs=len(rows),
                  excluded_train_val=excluded,
                  official_test_images_not_used=len(set(lookup) & lists['test']))
    return rows, report


def geographic_overlaps(rows):
    """Return positive-area overlaps in the SAME known CRS, using headers only.

    Missing/cross-CRS georeferencing is reported, not silently declared safe.
    """
    groups = defaultdict(list)
    for row in rows:
        if row.get('geo'):
            groups[row['geo']['crs']].append(row)
    overlaps = []
    for crs, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda r: r['geo']['bounds'][0])
        for i, a in enumerate(ordered):
            ax0, ay0, ax1, ay1 = a['geo']['bounds']
            for b in ordered[i + 1:]:
                bx0, by0, bx1, by1 = b['geo']['bounds']
                if bx0 >= ax1 - 1e-10:
                    break
                dx, dy = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
                # Ignore metadata roundoff smaller than one thousandth pixel.
                sx = min(a['geo']['pixel_scale'][0], b['geo']['pixel_scale'][0])
                sy = min(a['geo']['pixel_scale'][1], b['geo']['pixel_scale'][1])
                if dx > sx * .001 and dy > sy * .001:
                    overlaps.append((a['id'], b['id']))
    return overlaps


def make_splits(rows, seed, target_fraction):
    """Freeze regions without consulting masks or per-class frequencies."""
    regions = sorted({r['region'] for r in rows})
    if len(regions) < 4:
        raise ValueError('Need at least four geographical regions')
    lookup = {r['id']: r for r in rows}
    overlaps = geographic_overlaps(rows)
    # Regions sharing image footprints must be assigned to the same domain.
    parents = {region: region for region in regions}

    def find(region):
        while parents[region] != region:
            parents[region] = parents[parents[region]]
            region = parents[region]
        return region

    for a, b in overlaps:
        ra, rb = find(lookup[a]['region']), find(lookup[b]['region'])
        if ra != rb:
            parents[max(ra, rb)] = min(ra, rb)
    components = defaultdict(list)
    for region in regions:
        components[find(region)].append(region)
    ordered = sorted(components.values(), key=lambda g: digest(f'{seed}:target:{"|".join(g)}'))
    if len(ordered) < 2:
        raise ValueError('All regions overlap; no geographical holdout is possible')
    count = max(1, min(len(ordered) - 1, round(len(ordered) * target_fraction)))
    target_regions = {r for group in ordered[:count] for r in group}
    splits = {key: [] for key in ('source_train', 'source_val', 'target_train', 'target_test')}
    for row in rows:
        target = row['region'] in target_regions
        name = ('target_train' if target else 'source_train') if row['original_split'] == 'train' else (
            'target_test' if target else 'source_val')
        splits[name].append(row)
    # Official per-tile splits can have overlapping footprints. Keep held-out
    # Val tiles intact and remove overlapping Train tiles, using geometry only.
    heldout = {r['id'] for k in ('source_val', 'target_test') for r in splits[k]}
    removed = set()
    for a, b in overlaps:
        if a in heldout and lookup[b]['original_split'] == 'train':
            removed.add(b)
        if b in heldout and lookup[a]['original_split'] == 'train':
            removed.add(a)
    for name in ('source_train', 'target_train'):
        splits[name] = [r for r in splits[name] if r['id'] not in removed]
    if not all(splits.values()):
        raise ValueError('A geographical partition is empty')
    return splits, dict(source_regions=sorted(set(regions) - target_regions),
                        target_regions=sorted(target_regions), region_groups=ordered,
                        same_crs_positive_overlap_pairs=len(overlaps),
                        removed_overlapping_train_ids=sorted(removed),
                        georeferenced_images=sum(bool(r.get('geo')) for r in rows),
                        geometry_limitation='Only same-CRS north-up GeoTIFF footprints are checked; '
                        'unknown/cross-CRS geometry is not certified. Region isolation and pixel '
                        'duplicate checks are applied independently.')


def remap_labels(raw):
    import numpy as np
    if raw.ndim != 2 or raw.dtype != np.uint8:
        raise ValueError(f'Expected uint8 2-D OEM mask, got {raw.shape}/{raw.dtype}')
    if not np.all((raw <= 8) | (raw == 255)):
        raise ValueError(f'Unexpected raw OEM class ids: {np.unique(raw)}')
    labels = np.full(raw.shape, 255, dtype=np.uint8)
    valid = (raw >= 1) & (raw <= 8)
    labels[valid] = raw[valid] - 1
    return labels


def cache_pair(row, dataset, output):
    import cv2
    import numpy as np
    cv2.setNumThreads(0)
    image = cv2.imread(str(dataset / row['raw_image']), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape != (row['height'], row['width'], 3):
        raise ValueError(f'Invalid RGB image: {row["raw_image"]}')
    raw = cv2.imread(str(dataset / row['raw_mask']), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != image.shape[:2]:
        raise ValueError(f'Image/mask shape mismatch: {row["id"]}')
    labels = remap_labels(raw)
    paths = dict(image=f'images/{row["region"]}/{row["id"]}.png',
                 mask=f'masks/{row["region"]}/{row["id"]}.png')
    for name, array in [('image', image), ('mask', labels)]:
        path = output / paths[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            restored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if restored is None or not np.array_equal(restored, array):
                raise RuntimeError(f'Existing PNG differs from the original: {path}')
            continue
        ok, encoded = cv2.imencode('.png', array, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok or not np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED), array):
            raise RuntimeError(f'Lossless PNG roundtrip failed: {row["id"]}/{name}')
        temporary = path.with_name(path.name + '.partial')
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(path)
    return dict(id=row['id'], image_pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                raw_mask_pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                raw_label_histogram=np.bincount(raw.ravel(), minlength=256).tolist(),
                processed_label_histogram=np.bincount(labels.ravel(), minlength=256).tolist())


def prepare_dataset(root, dataset, seed, fraction, workers):
    import numpy as np
    output = root / 'processed/geo_v1'
    rows, inventory = inventory_dataset(dataset)
    splits, geography = make_splits(rows, seed, fraction)
    selected = sorted([r for values in splits.values() for r in values], key=lambda r: r['id'])
    hashes = {}
    for name, values in splits.items():
        manifests = []
        for row in sorted(values, key=lambda r: r['id']):
            item = dict(id=row['id'], region=row['region'], width=row['width'], height=row['height'],
                        image=f'images/{row["region"]}/{row["id"]}.png')
            if name != 'target_train':
                item['mask'] = f'masks/{row["region"]}/{row["id"]}.png'
            manifests.append(json.dumps(item, sort_keys=True))
        text = '\n'.join(manifests) + '\n'
        frozen_text(output / f'{name}.jsonl', text)
        hashes[name] = digest(text)
    plan = dict(protocol='OEM-Geo-v1', split_seed=seed, target_region_group_fraction=fraction,
                description='Custom geography-disjoint DG / inductive UDA from official labeled Train/Val; '
                'official Test is excluded. Not the official OEM UDA or leaderboard protocol.',
                classes=CLASSES, raw_to_processed={str(i): i-1 for i in range(1, 9)},
                ignore_raw=[0, 255], ignore_processed=255, reduce_zero_label=False,
                counts={k: len(v) for k, v in splits.items()},
                per_region={k: dict(sorted(Counter(r['region'] for r in v).items())) for k, v in splits.items()},
                geography=geography, inventory=inventory, manifest_sha256=hashes,
                inventory_sha256=digest(json.dumps(rows, sort_keys=True)),
                split_uses_label_pixels=False,
                audit_reads_target_masks_after_split_freeze=True,
                target_train_manifest_has_mask_paths=False,
                target_labels_for_training_or_checkpoint_selection=False,
                primary_metric='8-class mIoU on target_test; report per-class IoU as well',
                checkpoint_selection='source_val only, or a preregistered fixed final update count',
                images='lossless uint8 RGB PNG at original dimensions and GSD; cv2 loads BGR',
                training='native-resolution random 512x512 crops; ONLY images with a side below 512 '
                'are minimally upscaled preserving aspect ratio, to avoid unlabeled target padding',
                small_training_images={k: [r['id'] for r in v if min(r['width'], r['height']) < 512]
                                       for k, v in splits.items() if k.endswith('train')},
                evaluation='native-resolution 512x512 sliding windows, stride 341; '
                'pad to a multiple of 512, then remove padding before full-image IoU',
                archive_sha256=json.loads((root/'extracted/extraction_complete.json').read_text())['archive_sha256'])
    # This file is frozen BEFORE ANY mask pixels are inspected.
    write_json(output / 'protocol_plan.json', plan)
    write_json(output / 'raw_inventory.json', rows)
    print(json.dumps(dict(counts=plan['counts'], geography=geography), indent=2), flush=True)
    print('Split is frozen. Starting lossless conversion and post-split label audit.', flush=True)
    converted = {}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, result in enumerate(executor.map(lambda r: cache_pair(r, dataset, output), selected), 1):
            converted[result['id']] = result
            if i <= 3 or i % 100 == 0 or i == len(selected):
                print(f'Converted/audited {i}/{len(selected)}; elapsed={time.monotonic()-started:.1f}s', flush=True)
    ownership = {r['id']: name for name, values in splits.items() for r in values}
    owners = defaultdict(list)
    for row in selected:
        owners[converted[row['id']]['image_pixel_sha256']].append(row['id'])
    duplicates = [ids for ids in owners.values() if len(ids) > 1]
    cross_split = [ids for ids in duplicates if len({ownership[i] for i in ids}) > 1]
    if cross_split:
        write_json(output / 'duplicate_conflict.json', cross_split)
        raise RuntimeError('Pixel-identical images cross partitions; see duplicate_conflict.json')
    histograms, region_histograms = {}, {}
    for name, values in splits.items():
        histogram = np.zeros(256, dtype=np.int64)
        by_region = defaultdict(lambda: np.zeros(256, dtype=np.int64))
        for row in values:
            counts = np.array(converted[row['id']]['processed_label_histogram'], dtype=np.int64)
            histogram += counts
            by_region[row['region']] += counts
        histograms[name] = dict(classes={label: int(histogram[i]) for i, label in enumerate(CLASSES)},
                                ignored_pixels=int(histogram[255]), total_pixels=int(histogram.sum()))
        region_histograms[name] = {region: {label: int(h[i]) for i, label in enumerate(CLASSES)}
                                   for region, h in sorted(by_region.items())}
    report = dict(protocol='OEM-Geo-v1', split_frozen_before_mask_reads=True,
                  image_mask_pairs_checked=len(selected),
                  native_image_mask_alignment_checked=True, lossless_png_roundtrip_checked=True,
                  cross_split_pixel_duplicates=0, within_split_duplicate_groups=duplicates,
                  label_histograms=histograms, per_region_label_histograms=region_histograms,
                  audit_scope='Diagnostics only; labels never influence domain/partition selection')
    write_json(output / 'label_audit.json', report)
    write_json(output / 'pixel_checksums.json', converted)
    write_json(output / 'protocol.json', dict(plan, preparation_complete=True,
        label_audit_sha256=digest((output / 'label_audit.json').read_text()),
        pixel_checksums_sha256=digest((output / 'pixel_checksums.json').read_text())))
    print(f'Prepared OEM-Geo-v1 at {output}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO / 'dataset/OpenEarthMap')
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--unpack-only', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--target-fraction', type=float, default=.25)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.target_fraction < 1 or args.workers < 1:
        parser.error('target-fraction must be in (0, 1), workers must be positive')
    root = args.root.resolve()
    extracted = extract_archive(root)
    if not args.extract_only:
        dataset = expand_nested_zip(extracted)
        if not args.unpack_only:
            prepare_dataset(root, dataset, args.seed, args.target_fraction, args.workers)


if __name__ == '__main__':
    main()
