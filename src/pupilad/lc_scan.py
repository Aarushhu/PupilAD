"""Can LC contrast be measured automatically on the ds001242 scans? No: it isn't repeatable.

Neuromelanin makes the LC slightly brighter than the tissue around it (Clewett et al., 2016). Each
scan is aligned to one reference, first the whole head and then the brainstem. In the original scan
the LC is the brightest 3x3 spot beside the floor of the fourth ventricle, on each side. Contrast
is (LC - pons) / pons. The check is whether two scans of one person agree. No pupil data is used.

Needs SimpleITK, which isn't a project dependency. `pupilad lc-scan --input <ds001242 folder>`
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from pupilad.paths import RESULTS_DIR

PIXEL_MM = 0.43
REFERENCE = "sub-05"  # a clear scan with all 11 slices
BRAINSTEM = (256, 270, 6)  # its centre in the reference, in voxels
LC_POINT = (256, 237)  # behind the pons, at the ventricle
LC_SLICES = (6, 7)


def icc(pairs):
    """One-way ICC(1,1) of two measurements per person (Shrout & Fleiss, 1979)."""
    pairs = np.asarray(pairs, dtype=float)
    between = 2 * pairs.mean(axis=1).var(ddof=1)
    within = ((pairs - pairs.mean(axis=1, keepdims=True)) ** 2).sum() / len(pairs)
    return float((between - within) / (between + within))


def register(fixed, moving, transform, mask, shrink, smooth, step):
    import SimpleITK as sitk

    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(40)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.15, 1)
    r.SetInterpolator(sitk.sitkLinear)
    if mask is not None:
        r.SetMetricFixedMask(mask)
    r.SetOptimizerAsRegularStepGradientDescent(step, 1e-3, 120)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel(shrink)
    r.SetSmoothingSigmasPerLevel(smooth)
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInitialTransform(transform, False)
    found = r.Execute(fixed, moving)
    return found.GetNthTransform(0) if isinstance(found, sitk.CompositeTransform) else found


def align(fixed, moving):
    import SimpleITK as sitk

    size, half = fixed.GetSize(), int(32 / PIXEL_MM)
    x, y, _ = BRAINSTEM
    box = np.zeros(size[::-1], np.uint8)
    box[:, y - half : y + half, x - half : x + half] = 1
    mask = sitk.GetImageFromArray(box)
    mask.CopyInformation(fixed)
    start = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    head = sitk.Euler3DTransform(register(fixed, moving, start, None, [8, 4], [4, 2], 2.0))
    affine = sitk.AffineTransform(3)
    affine.SetMatrix(head.GetMatrix())
    affine.SetCenter(head.GetCenter())
    affine.SetTranslation(head.GetTranslation())
    return register(fixed, moving, affine, mask, [2, 1], [1, 0.5], 0.5)


def side_contrasts(window):
    """LC contrast on each side of one slice. `window` is 100 x 100 pixels, ventricle near (40, 50)."""
    window = window / np.median(window[58:78, 35:65])  # central pons
    smooth = ndimage.gaussian_filter(window, 0.5 / PIXEL_MM)
    yy, xx = np.mgrid[:100, :100]
    labels, count = ndimage.label(smooth < 0.8)
    best = None
    for number in range(1, count + 1):
        here = labels == number
        if 6 < here.sum() * PIXEL_MM**2 < 400:
            cy, cx = yy[here].mean(), xx[here].mean()
            distance = np.hypot(cy - 40, cx - 50) * PIXEL_MM
            if distance < 9 and (best is None or distance < best[0]):
                best = (distance, here, cy, cx)
    if best is None:
        return []
    _, ventricle, cy, cx = best
    away = ndimage.distance_transform_edt(~ventricle) * PIXEL_MM
    spot, sideways = ndimage.uniform_filter(window, 3), (xx - cx) * PIXEL_MM
    found = []
    for side in (-1, 1):
        zone = (away > 1) & (away < 4.5) & (yy > cy) & (smooth > 0.85)
        zone &= (sideways * side > 2) & (sideways * side < 8)
        if zone.sum() > 20:
            found.append(float(spot[zone].max() - 1))
    return found


def measure(fixed, moving):
    import SimpleITK as sitk

    transform, image = align(fixed, moving), sitk.GetArrayFromImage(moving)
    found, used = [], set()
    for level in LC_SLICES:
        point = fixed.TransformContinuousIndexToPhysicalPoint((*LC_POINT, level))
        index = moving.TransformPhysicalPointToContinuousIndex(transform.TransformPoint(point))
        x, y, s = (int(round(v)) for v in index)
        if s in used or not (0 <= s < len(image) and 60 < x < 450 and 60 < y < 440):
            continue
        used.add(s)
        found += side_contrasts(image[s, y - 40 : y + 60, x - 50 : x + 50].astype(float))
    return float(np.mean(found)) if found else np.nan


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pupilad lc-scan")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)  # so that a rerun gives the same numbers
    files = sorted(args.input.glob("sub-*/anat/.bidsignore_*melanin_T1w.nii.gz"))
    fixed = sitk.ReadImage(str(next(f for f in files if REFERENCE in f.name)), sitk.sitkFloat32)
    with ThreadPoolExecutor(args.jobs) as pool:
        values = list(
            pool.map(lambda f: measure(fixed, sitk.ReadImage(str(f), sitk.sitkFloat32)), files)
        )
    table = pd.DataFrame({"person": [f.parts[-3] for f in files], "contrast": values}).dropna()
    group = pd.read_csv(args.input / "participants.tsv", sep="\t", index_col=0)["group"]
    people = table.groupby("person")["contrast"].mean()
    twice = table.groupby("person")["contrast"].apply(list)
    pairs = np.array([v for v in twice if len(v) == 2])
    rng = np.random.default_rng(0)
    draws = [icc(pairs[rng.integers(0, len(pairs), len(pairs))]) for _ in range(2000)]
    result = {
        "n_scans": len(files),
        "n_scans_measured": len(table),
        "mean_sd_n": {
            name: [round(float(v.mean()), 3), round(float(v.std()), 3), len(v)]
            for name, v in people.groupby(group)
        },
        "published_mean_sd_n": {"older": [0.181, 0.045, 23], "younger": [0.153, 0.041, 33]},
        "repeatability_icc": round(icc(pairs), 2),
        "repeatability_icc_ci95": [round(float(q), 2) for q in np.percentile(draws, [2.5, 97.5])],
        "n_scanned_twice": len(pairs),
        "usable": icc(pairs) >= 0.5,
    }
    output = RESULTS_DIR / "pupil_link"
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1) + "\n"
    (output / "lc_scan_check.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
