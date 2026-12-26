#!/usr/bin/env python
"""Freeze a metadata-based, zone-disjoint FLAIR1 UDA protocol (no label reads)."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def holdout_by_zone(records, fraction, seed, tag):
    domains = defaultdict(lambda: defaultdict(list))
    for row in records:
        domains[row['domain']][row['zone']].append(row)
    train, heldout = [], []
    selected = {}
    for domain, zones in sorted(domains.items()):
        keys = sorted(zones, key=lambda z: digest(f'{seed}:{tag}:{domain}:{z}'))
        n = max(1, min(len(keys) - 1, round(len(keys) * fraction)))
        if len(keys) < 2:
            raise ValueError(f'Not enough zones in {domain}')
        selected[domain] = keys[:n]
        for z in keys:
            (heldout if z in selected[domain] else train).extend(zones[z])
    return train, heldout, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/flair1')
    parser.add_argument('--output', default='data/flair1/uda_geo_v1')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    root, output = Path(args.root).resolve(), Path(args.output)
    metadata_path = root / 'metadata/flair-1_metadata_aerial.json'
    metadata = json.loads(metadata_path.read_text())
    records, seen = {}, set()
    for split in ('train', 'val', 'test'):
        records[split] = []
        for path in sorted((root / split / 'images').glob('*.tif')):
            stem = path.stem
            if stem in seen or stem not in metadata:
                raise ValueError(f'Duplicate or unmatched patch: {stem}')
            seen.add(stem)
            mask = root / split / 'masks' / path.name
            if not mask.is_file():
                raise FileNotFoundError(mask)
            row = dict(metadata[stem], id=stem,
                       image=str(path.relative_to(root)),
                       mask=str(mask.relative_to(root)))
            records[split].append(row)
    assert seen == set(metadata), 'The local dataset does not match official metadata'
    source = records['train'] + records['val']
    target = records['test']
    source_domains = {r['domain'] for r in source}
    target_domains = {r['domain'] for r in target}
    assert len(source_domains) == 40 and len(target_domains) == 10
    assert not source_domains & target_domains
    source_train, source_val, source_zones = holdout_by_zone(source, .10, args.seed, 'source')
    target_train, target_test, target_zones = holdout_by_zone(target, .20, args.seed, 'target')
    splits = dict(source_train=source_train, source_val=source_val,
                  target_train=target_train, target_test=target_test)
    split_sets = {}
    for name, rows in splits.items():
        split_sets[name] = {(r['domain'], r['zone']) for r in rows}
    for a, sa in split_sets.items():
        for b, sb in split_sets.items():
            if a != b:
                assert not sa & sb, f'Zone leakage: {a}/{b}'
    # Geometry check uses metadata only, including adjacent zones touching.
    # A 512-pixel patch spans 102.4 metres. Distinct-zone overlaps are invalid.
    from scipy.spatial import cKDTree
    geometry_checks = {}
    for a, b in [('source_train', 'source_val'), ('target_train', 'target_test')]:
        xy_a = np.array([[r['patch_centroid_x'], r['patch_centroid_y']] for r in splits[a]])
        xy_b = np.array([[r['patch_centroid_x'], r['patch_centroid_y']] for r in splits[b]])
        distances, _ = cKDTree(xy_a).query(xy_b, p=np.inf)
        overlapping = int((distances < 102.4 - 1e-4).sum())
        if overlapping:
            raise ValueError(f'{overlapping} spatially overlapping patches: {a}/{b}')
        geometry_checks[f'{a}/{b}'] = dict(overlapping_patches=overlapping,
                                            min_chebyshev_distance_m=float(distances.min()))
    output.mkdir(parents=True, exist_ok=True)
    manifest_hashes = {}
    for name, rows in splits.items():
        export = []
        for row in sorted(rows, key=lambda r: r['id']):
            item = dict(row)
            if name == 'target_train':
                item.pop('mask')  # Training cannot resolve target label files.
            export.append(json.dumps(item, sort_keys=True))
        text = '\n'.join(export) + '\n'
        path = output / f'{name}.jsonl'
        if path.exists() and path.read_text() != text:
            raise RuntimeError(f'Refusing to change an existing protocol: {path}')
        path.write_text(text)
        manifest_hashes[name] = digest(text)
    report = dict(
        protocol='FLAIR1-UDA-Geo-v1', seed=args.seed,
        description='Custom inductive UDA, official 40 source / 10 target domains; zone-disjoint holdouts.',
        source_domains=sorted(source_domains), target_domains=sorted(target_domains),
        source_val_zones=source_zones, target_test_zones=target_zones,
        counts={k: len(v) for k, v in splits.items()},
        zone_counts={k: len(v) for k, v in split_sets.items()},
        per_domain={k: dict(sorted(Counter(r['domain'] for r in v).items())) for k, v in splits.items()},
        geometry_checks=geometry_checks, manifest_sha256=manifest_hashes,
        metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        channels='RGB = TIFF bands 1,2,3; bands 4,5 unused for all methods',
        labels='raw 1..12 -> 0..11; raw 13..19 -> 12 (other); raw 0 or 255 -> ignore 255',
        primary_metric='13-class mIoU on independent target_test at the fixed final iteration',
        checkpoint_selection='source_val only; target_test evaluated only after training',
        target_train_labels_read=False,
    )
    (output / 'protocol.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('protocol', 'counts', 'zone_counts', 'geometry_checks')}, indent=2))


if __name__ == '__main__':
    main()
