#!/usr/bin/env python3
"""Recompute E1 ground-truth metrics using compare_images.py's definitions.

Usage: loss/.venv/bin/python loss/compare_e1.py
"""
import argparse
import csv
from pathlib import Path
import re

import numpy as np

from compare_images import compute_metrics, load_image


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=root / "experiments/E1")
    parser.add_argument("--ground-truth-dir", type=Path, default=root / "experiments")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    gt_dir = args.ground_truth_dir.resolve()
    output = args.output or experiment / "ground_truth_metrics.csv"

    scenes = ("Barcelona", "Contemporary", "Crown", "Ganesha", "Sportscar")
    cases = []
    for image in sorted(experiment.rglob("*.exr")):
        relative = image.relative_to(experiment)
        match = re.fullmatch(r"(.+)_seed([0-9]+)\.exr", image.name)
        if len(relative.parts) != 2 or relative.parts[0] not in scenes or not match:
            raise ValueError(f"Unexpected image path: {image}")
        scene = relative.parts[0]
        config, seed = match.groups()
        reference = gt_dir / f"GT_PBRT_{scene.upper()}_2048.exr"
        cases.append((scene, config, int(seed), reference, image))
    if not cases:
        raise SystemExit(f"No E1 images found in {experiment}")
    cases.sort(key=lambda case: case[:3])
    missing = sorted({str(case[3]) for case in cases if not case[3].is_file()})
    if missing:
        raise SystemExit("Missing ground truths:\n" + "\n".join(missing))

    rows = []
    cached_path = None
    for index, (scene, config, seed, ref_path, image_path) in enumerate(cases, 1):
        if ref_path != cached_path:
            reference = load_image(str(ref_path))
            if not np.isfinite(reference).all():
                raise ValueError(f"Nonfinite pixels in ground truth: {ref_path}")
            cached_path = ref_path
        image = load_image(str(image_path))
        if reference.shape != image.shape:
            raise ValueError(f"Shape mismatch: {ref_path}: {reference.shape}; "
                             f"{image_path}: {image.shape}")
        if not np.isfinite(image).all():
            raise ValueError(f"Nonfinite pixels in render: {image_path}")
        rows.append({
            "scene": scene, "config": config, "seed": seed,
            "reference": str(ref_path), "image": str(image_path),
            **compute_metrics(reference, image),
        })
        print(f"[{index}/{len(cases)}] {scene}/{image_path.name}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"Saved {len(rows)} comparisons to {output}")


if __name__ == "__main__":
    main()
