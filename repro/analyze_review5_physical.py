r"""Offline judge for review-5 direct physical PSFs and grouped shape analysis.

Require all 48 operators and 5760 finite rows on the fixed 120 generated EDM images. Evaluate
both coordinates at the same operators and rFFT-u0=.4 calibration. First apply the exponent
from only the seven original smooth references to each of the eight new direct PSFs. Then run
leave-one-kernel-category-out one_power fits over the 15 original smooth/validation/R4 shapes
plus these eight stress shapes (23 total), pooling all held-out categories rather than selecting
successful ones. Report per-shape/category distributions and whole-image bootstrap intervals.
This is a broader post-hoc stress analysis, not a newly independent model-selection test, a
random sample of all blur kernels, a universal physical-kernel law or a restoration benchmark.
Nonpositive means and failed fits are recorded; no clipping or selective family removal.
A post-measurement judge audit exponentiates the interpolated log full-grid coordinate and
excludes every measurement used for calibration from scored rows. Thus an exact rFFT-u0=.4
operator leaves four scored in-domain points, while the two defocus families use two bracketing
log-log interpolation measurements and leave three. The pre-correction judge and source hashes
are retained for the separate anchor-fix audit; no raw measurement is changed.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import SMOOTH, error_summary, fit_integrated
from analyze_review5_coordinates import load_existing, predict
from analyze_review5_real import pooled_safe
from review5_operators import sha256_array

SMOOTH_NAMES = ["%s/%g" % key for key in SMOOTH]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def normalise_category(value):
    return {"Airy": "airy", "Moffat": "moffat", "Gaussian": "gaussian",
            "Gaussian-power": "gaussian"}.get(value, value)


def load_physical():
    path = os.path.join(RESULTS, "review5_physical_kernels.json")
    with open(path) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or len(raw["rows"]) != 5760 or raw["cfg"]["nimg"] != 120:
        raise RuntimeError("Incomplete direct physical PSF raw data")
    if len(raw["cfg"]["operators"]) != 48 or raw["cfg"]["shape_count"] != 8:
        raise RuntimeError("Wrong direct physical PSF protocol")
    kernel_path = os.path.join(RESULTS, "review5_physical_kernels_operators.npz")
    with np.load(kernel_path) as kernels:
        for op in raw["cfg"]["operators"]:
            kernel = kernels["op%03d_kernel" % op["op_index"]]
            if kernel.shape != (63, 63) or np.min(kernel) < 0 or abs(kernel.sum() - 1) > 1e-12:
                raise RuntimeError("Physical kernel guard failed")
            if sha256_array(kernel) != op["kernel_sha256"]:
                raise RuntimeError("Physical kernel hash mismatch")
    curves = {}
    for shape in sorted({op["shape"] for op in raw["cfg"]["operators"]}):
        entries = []
        metadata = []
        for op in raw["cfg"]["operators"]:
            if op["shape"] != shape:
                continue
            rows = [row for row in raw["rows"] if row["op_index"] == op["op_index"]]
            if len(rows) != 120 or len({row["img"] for row in rows}) != 120:
                raise RuntimeError("Missing or duplicate physical rows")
            rows.sort(key=lambda row: row["img"])
            values = np.asarray([row["lambda"] for row in rows], dtype=np.float64)
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite physical Lambda")
            entries.append((op["u_rfft"], op["u_full"], values))
            metadata.append({key: value for key, value in op.items()
                             if key in {"id", "target_u_rfft", "target_absolute_error", "scale",
                                        "u_rfft", "u_full", "kernel_min", "kernel_sum"}})
        entries.sort(key=lambda entry: entry[0])
        category = next(op["category"] for op in raw["cfg"]["operators"] if op["shape"] == shape)
        curves[shape] = {
            "rfft": (np.asarray([entry[0] for entry in entries]),
                     np.stack([entry[2] for entry in entries], axis=1)),
            "full": (np.asarray([entry[1] for entry in entries]),
                     np.stack([entry[2] for entry in entries], axis=1)),
            "category": normalise_category(category),
            "construction": "direct_spatial_psf", "operator_metadata": metadata}
    return raw, curves, kernel_path


def distribution(rows):
    values = np.asarray([row["relative_rmse"] for row in rows
                         if row.get("relative_rmse") is not None])
    if not len(values):
        return None
    return {"count": len(values), "min": float(values.min()),
            "q25": float(np.percentile(values, 25)), "median": float(np.median(values)),
            "q75": float(np.percentile(values, 75)), "max": float(values.max()),
            "mean": float(values.mean())}


def finite_prediction(fit, curve, coordinate, indices=None):
    try:
        result = predict(fit, curve, coordinate, indices)
    except (RuntimeError, ValueError, FloatingPointError) as error:
        return {"error": str(error)}
    numeric = np.asarray(result["observed"] + result["predicted"], dtype=np.float64)
    if (not np.isfinite(numeric).all() or not math.isfinite(result["relative_rmse"])
            or not math.isfinite(result["log_rmse"])):
        return {"error": "Nonpositive or nonfinite calibration/prediction"}
    return result


def frozen_external(curves, coordinate):
    existing, _ = load_existing()
    fit = fit_integrated({shape: existing[shape][coordinate] for shape in SMOOTH_NAMES},
                         model="one_power")
    per_shape = {shape: finite_prediction(fit, curve, coordinate)
                 for shape, curve in curves.items()}
    valid = [row for row in per_shape.values() if "error" not in row]
    rng = np.random.default_rng(20261224)
    intervals = {}
    for shape, curve in curves.items():
        values = []
        excluded = 0
        for _ in range(2000):
            indices = rng.integers(0, 120, size=120)
            result = finite_prediction(fit, curve, coordinate, indices)
            if "error" in result:
                excluded += 1
            else:
                values.append(result["relative_rmse"])
        intervals[shape] = {"relative_rmse95": np.percentile(values, [2.5, 97.5]).tolist()
                            if values else None, "excluded_replicates": excluded}
    return {"fit": fit, "per_shape": per_shape,
            "pooled": pooled_safe(valid) if valid else None,
            "shape_distribution": distribution(valid),
            "image_bootstrap": intervals}


def grouped_cv(all_curves, coordinate):
    categories = sorted({curve["category"] for curve in all_curves.values()})
    folds = {}
    all_rows = []
    for held in categories:
        train = {shape: curve[coordinate] for shape, curve in all_curves.items()
                 if curve["category"] != held}
        try:
            fit = fit_integrated(train, model="one_power")
        except RuntimeError as error:
            folds[held] = {"error": str(error), "held_shapes": [shape for shape, curve in all_curves.items()
                                                              if curve["category"] == held]}
            continue
        per_shape = {}
        for shape, curve in all_curves.items():
            if curve["category"] == held:
                result = finite_prediction(fit, curve, coordinate)
                per_shape[shape] = result
                if "error" not in result:
                    all_rows.append(result)
        folds[held] = {"fit": fit, "per_shape": per_shape,
                       "held_shapes": list(per_shape)}
    held_shape_rows = [row for fold in folds.values() for row in fold.get("per_shape", {}).values()
                       if "error" not in row]
    return {"folds": folds, "pooled_all_categories": pooled_safe(all_rows) if all_rows else None,
            "shape_distribution_all_categories": distribution(held_shape_rows),
            "failed_categories": [key for key, value in folds.items() if "error" in value]}


def main():
    raw, physical, kernel_path = load_physical()
    existing, _ = load_existing()
    for curve in existing.values():
        curve["category"] = normalise_category(curve["category"])
    all_curves = dict(existing)
    all_curves.update(physical)
    if len(all_curves) != 23:
        raise RuntimeError("Expected 23 distinct shapes")
    output = {"cfg": {"criteria": __doc__, "analysis": "post-hoc expanded physical stress test",
                      "shape_count": 23, "new_physical_shape_count": 8,
                      "script_sha256": sha256(__file__)}, "coordinates": {}}
    for coordinate in ("rfft", "full"):
        output["coordinates"][coordinate] = {
            "new_physical_frozen_exponent": frozen_external(physical, coordinate),
            "leave_one_category_out_23_shapes": grouped_cv(all_curves, coordinate)}
    output["physical_operator_definitions"] = {
        shape: curve["operator_metadata"] for shape, curve in physical.items()}
    output["coordinate_differences"] = {
        shape: {"min_rfft_minus_full": float(np.min(curve["rfft"][0] - curve["full"][0])),
                "max_rfft_minus_full": float(np.max(curve["rfft"][0] - curve["full"][0]))}
        for shape, curve in physical.items()}
    output["source_sha256"] = {
        "review5_physical_kernels.json": sha256(os.path.join(RESULTS, "review5_physical_kernels.json")),
        "review5_physical_kernels_operators.npz": sha256(kernel_path)}
    destination = os.path.join(RESULTS, "review5_physical_analysis.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    for coordinate in ("rfft", "full"):
        entry = output["coordinates"][coordinate]
        print("[physical]", coordinate,
              entry["new_physical_frozen_exponent"]["pooled"],
              entry["leave_one_category_out_23_shapes"]["pooled_all_categories"], flush=True)
        for shape, result in entry["new_physical_frozen_exponent"]["per_shape"].items():
            print("[shape]", shape, result.get("relative_rmse"), result.get("error"), flush=True)
    print("[saved]", destination, flush=True)


if __name__ == "__main__":
    main()
