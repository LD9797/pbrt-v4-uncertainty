#!/usr/bin/env python3
"""Compare all 100 E2 images to their scene's 2048-spp ground truth.

Run from any directory with loss/.venv/bin/python loss/compare_e2.py.
Reuses compare_images.py's loading and metric definitions without its GUI.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from compare_images import compute_metrics, load_image


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=root / "experiments/E2")
    parser.add_argument("--ground-truth-dir", type=Path, default=root / "experiments")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    gt_dir = args.ground_truth_dir.resolve()
    output = args.output or experiment / "ground_truth_metrics.csv"

    scenes = ("Crown", "Barcelona", "Ganesha", "Sportscar", "Contemporary")
    cases = []
    for scene in scenes:
        reference = gt_dir / f"GT_PBRT_{scene.upper()}_2048.exr"
        for representation in ("LINEAR", "LOG"):
            for seed in range(10):
                image = experiment / "images" / f"{scene}_{representation}_seed{seed}.exr"
                cases.append((scene, representation, seed, reference, image))

    # Check the full design before computing or replacing any result file.
    missing = sorted({str(path) for *_, ref, image in cases
                      for path in (ref, image) if not path.is_file()})
    if missing:
        raise SystemExit("Missing input files:\n" + "\n".join(missing))

    rows = []
    cached_path = None
    for index, (scene, representation, seed, ref_path, image_path) in enumerate(cases, 1):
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
            "scene": scene, "representation": representation, "seed": seed,
            "reference": str(ref_path), "image": str(image_path),
            **compute_metrics(reference, image),
        })
        print(f"[{index}/100] {image_path.name}", flush=True)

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
