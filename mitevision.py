"""Batch phenotyping for two-spotted spider mites."""
import argparse
import csv
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from download_models import MODELS, ROOT, digest
from inference.counts_report import iter_input_images, validate_directories

KEY = 'Image_relative_path'
WEIGHTS = ROOT / 'leaf_damage/weights/VGG_model_ep048.tar'


def summarize(scores, threshold):
    if not scores:
        raise ValueError('No patches met the leaf coverage requirement')
    return dict(Patches=len(scores), Mean_damage_probability=sum(scores)/len(scores),
                Positive_patches_pct=100*sum(p >= threshold for p in scores)/len(scores))


def summarize_leaf_area(mask, scored, pixel_scores, threshold):
    leaf_pixels = int(mask.sum())
    scored_pixels = int(scored.sum())
    damaged_pixels = int((scored & (pixel_scores >= threshold)).sum())
    return dict(
        Leaf_area_px=leaf_pixels,
        Scored_leaf_area_px=scored_pixels,
        Scored_leaf_area_pct=100 * scored_pixels / leaf_pixels,
        Flagged_leaf_area_px=damaged_pixels,
        Flagged_scored_leaf_area_pct=100 * damaged_pixels / scored_pixels if scored_pixels else None,
        Estimated_leaf_damage_pct=100 * damaged_pixels / leaf_pixels if scored_pixels == leaf_pixels else None,
    )


def damage(a, images, metadata):
    sys.path.insert(0, str(ROOT / 'leaf_damage'))
    import numpy as np
    import torch
    from PIL import Image
    from evaluate import load_model
    from full_disk_saliency import PATCH_SIZE as size, window_positions

    model, transform, device = load_model(a.checkpoint, a.device)
    norm = transform.transforms[-1]
    metadata.update(device_used=str(device), patch_size=size, means=norm.mean, stds=norm.std)
    for rel in images:
        row = {KEY: rel, 'Damage_status': 'ok', 'Damage_error': ''}
        try:
            with Image.open(a.input / rel) as src:
                rgb = np.asarray(src.convert('RGB'))
            h, w = rgb.shape[:2]
            mask = None
            if a.masks:
                with Image.open(a.masks / (rel + '.png')) as src:
                    mask = np.asarray(src.convert('L')) >= 128
                if mask.shape != (h, w):
                    raise ValueError('Mask dimensions differ from image')
                if not mask.any():
                    raise ValueError('Mask contains no leaf pixels')
            elif a.auto_mask:
                from leaf_damage.leaf_mask import focus_leaf_mask

                mask = focus_leaf_mask(rgb)
                mask_path = a.output / 'leaf_masks' / (rel + '.png')
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(mask_path)
                row['Leaf_mask'] = str(mask_path)
            padded = np.pad(rgb, ((0,max(0,size-h)),(0,max(0,size-w)),(0,0)), mode='edge')
            scores = []
            total = np.zeros((h,w), dtype=np.float32)
            count = np.zeros_like(total)
            for y in window_positions(max(h,size), size, a.stride):
                for x in window_positions(max(w,size), size, a.stride):
                    region = np.s_[y:y+size, x:x+size]
                    if mask is not None:
                        leaf_fraction = mask[region].mean()
                        if leaf_fraction == 0 or leaf_fraction < a.min_leaf:
                            continue
                    with torch.inference_mode():
                        tensor = transform(padded[region].copy()).unsqueeze(0).to(device)
                        score = model(tensor).softmax(1)[0,1].item()
                    if not np.isfinite(score):
                        raise ValueError('Nonfinite classifier output')
                    scores.append(score)
                    total[region] += score
                    count[region] += 1
            valid = count > 0
            if mask is not None:
                valid &= mask
            p = np.divide(total, count, out=total, where=valid)
            if mask is not None:
                row.update(summarize_leaf_area(mask, valid, p, a.threshold))
            stats = summarize(scores, a.threshold)
            overlay = rgb.copy()
            colors = np.stack([255*p,255*(1-p),np.zeros_like(p)], axis=-1)
            overlay[valid] = .45*rgb[valid] + .55*colors[valid]
            path = a.output / 'maps' / (rel + '.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(overlay).save(path)
            row.update(stats, Damage_map=str(path))
        except (OSError, ValueError, RuntimeError) as exc:
            row.update(Damage_status='error', Damage_error=str(exc))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['detect','damage','analyze'])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=MODELS, default='v210')
    parser.add_argument('--weights', type=Path, help='Override detector file for selected version')
    parser.add_argument('--checkpoint', type=Path, default=WEIGHTS)
    parser.add_argument('--confidence', type=float, default=.5)
    parser.add_argument('--threshold', type=float, default=.5, help='Cutoff for patch scores and stitched leaf-pixel scores')
    parser.add_argument('--stride', type=int, default=224)
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument('--masks', type=Path, help='Parallel folder of binary leaf masks')
    masks.add_argument('--auto-mask', action='store_true', help='Generate focus-based leaf masks for Blackbird images')
    parser.add_argument('--min-leaf', type=float,
                        help='Minimum leaf fraction per patch. Use 0 to score every patch that touches the leaf.')
    parser.add_argument('--device', default='auto', help='Classifier device')
    a = parser.parse_args()
    if a.min_leaf is None:
        a.min_leaf = 0 if a.auto_mask else .5
    a.weights = a.weights or ROOT / 'models' / MODELS[a.model][0]
    try:
        validate_directories(a.input, a.output)
    except ValueError as exc:
        parser.error(str(exc))
    if a.input.resolve() in a.output.resolve().parents:
        parser.error('Keep the output outside the input tree')
    if a.masks and (not a.masks.is_dir() or a.masks.resolve().is_relative_to(a.input.resolve())):
        parser.error('Provide a separate mask directory outside the input tree')
    if not (0 <= a.confidence <= 1 and 0 <= a.threshold <= 1 and 0 <= a.min_leaf <= 1 and 1 <= a.stride <= 448):
        parser.error('Invalid threshold, coverage or stride')
    images = [Path(x).relative_to(a.input).as_posix() for x in iter_input_images(a.input,a.output)]
    if not images:
        parser.error('No JPEG or PNG images found')
    files = {}
    if a.mode != 'damage':
        files['detector'] = a.weights
    if a.mode != 'detect':
        files['classifier'] = a.checkpoint
    for task, path in files.items():
        if not path.is_file():
            key = 'vgg16' if task == 'classifier' else a.model
            parser.error(f'Missing checkpoint: {path}. Check your path or install default weights with python download_models.py --model {key}')
    if a.output.exists() and any(a.output.iterdir()):
        parser.error('Choose a new or empty output directory')
    a.output.mkdir(parents=True, exist_ok=True)
    meta = dict(arguments=vars(a), python=platform.python_version(),
                packages={k:version(k) for k in ['torch','torchvision','ultralytics','numpy','pillow','opencv-python','supervision']},
                sha256={k:digest(v) for k,v in files.items()}, status='started')
    manifest = a.output / 'run.json'
    manifest.write_text(json.dumps(meta, indent=2, default=str))
    rows = {rel:{KEY:rel} for rel in images}
    failed = False
    if a.mode != 'damage':
        dest = a.output / 'detection'
        result = subprocess.run([sys.executable, str(ROOT/'inference/inference_testing.py'),
            '--base_dir', str(a.input), '--output_dir', str(dest), '--model_path', str(a.weights),
            '--model_versions', a.model[1:], '--confidence_threshold', str(a.confidence)])
        report = dest / 'results_wide.csv'
        if not report.exists():
            raise SystemExit('Detection failed before creating results')
        with report.open() as f:
            detected = {r[KEY]:r for r in csv.DictReader(f)}
        if detected.keys() != rows.keys():
            raise SystemExit('Incomplete detection report')
        rows = detected
        failed = result.returncode != 0
    if a.mode != 'detect':
        for r in damage(a, images, meta):
            rows[r[KEY]].update(r)
            failed |= r['Damage_status'] != 'ok'
    fields = list(dict.fromkeys(k for r in rows.values() for k in r))
    with (a.output/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    meta['status'] = 'errors' if failed else 'complete'
    manifest.write_text(json.dumps(meta, indent=2, default=str))
    print(a.output/'summary.csv')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
