r"""Offline judge for review-5 real-image scaling; no model evaluation or form selection.

Require complete 100-image, 11-shape, six-operator raw files for BSDS and class-balanced
CIFAR-10. Use the frozen default_rng(20261224) 50/50 split stored in each raw config. Fit
one_power only on fitting-image means of the seven smooth references, calibrate every shape
on fitting images at rFFT u0=.4, and evaluate four non-anchor points on the other 50 images.
Repeat for u_full at identical operators and for the other dataset's exponent. Report all-shape
errors, per-shape distributions, test-image bootstrap intervals, CIFAR-10 classes and BSDS
input-spectrum tertiles. Full-100 fits are descriptive, not independent validation. No clipping,
semantic BSDS labels, controlled-resolution claim or shape-population confidence interval.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import SMOOTH, error_summary, fit_integrated, pooled_error
from analyze_review5_coordinates import coordinate_at_rfft_anchor

SMOOTH_NAMES = ["%s/%g" % key for key in SMOOTH]
DATASETS = {"bsds": "review5_bsds_scaling.json", "cifar10": "review5_cifar10_scaling.json"}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_dataset(filename):
    path = os.path.join(RESULTS, filename)
    with open(path) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or len(raw["rows"]) != 6600 or raw["cfg"]["nimg"] != 100:
        raise RuntimeError("Incomplete real-image raw data: " + filename)
    if len(raw["cfg"]["operators"]) != 66 or raw["cfg"]["shape_count"] != 11:
        raise RuntimeError("Wrong real-image protocol")
    split = np.random.default_rng(20261224).permutation(100)
    if raw["cfg"]["fit_indices"] != split[:50].tolist() or raw["cfg"]["test_indices"] != split[50:].tolist():
        raise RuntimeError("Frozen image split mismatch")
    curves = {}
    for shape in sorted({op["shape"] for op in raw["cfg"]["operators"]}):
        entries = []
        for op in raw["cfg"]["operators"]:
            if op["shape"] != shape:
                continue
            rows = [row for row in raw["rows"] if row["op_index"] == op["op_index"]]
            if len(rows) != 100 or len({row["img"] for row in rows}) != 100:
                raise RuntimeError("Missing or duplicate rows for " + shape)
            rows.sort(key=lambda row: row["img"])
            values = np.asarray([row["lambda"] for row in rows], dtype=np.float64)
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite raw Lambda")
            if any(abs(row["u_rfft"] - op["u_rfft"]) > 1e-12 or
                   abs(row["u_full"] - op["u_full"]) > 1e-12 for row in rows):
                raise RuntimeError("Raw coordinate mismatch")
            entries.append((op["u_rfft"], op["u_full"], values, op["category"], op["construction"]))
        entries.sort(key=lambda entry: entry[0])
        curves[shape] = {
            "rfft": (np.asarray([entry[0] for entry in entries]),
                     np.stack([entry[2] for entry in entries], axis=1)),
            "full": (np.asarray([entry[1] for entry in entries]),
                     np.stack([entry[2] for entry in entries], axis=1)),
            "category": entries[0][3], "construction": entries[0][4]}
    return raw, curves


def safe_fit(curves, coordinate, indices):
    train = {shape: (curves[shape][coordinate][0], curves[shape][coordinate][1][indices])
             for shape in SMOOTH_NAMES}
    nonpositive = {}
    for shape, (_, values) in train.items():
        means = values.mean(axis=0)
        if np.any(means <= 0):
            nonpositive[shape] = np.flatnonzero(means <= 0).tolist()
    if nonpositive:
        return None, {"reason": "nonpositive training means; no log fit or clipping", "cells": nonpositive}
    try:
        return fit_integrated(train, model="one_power"), None
    except RuntimeError as error:
        return None, {"reason": str(error)}


def predictor(fit, curve, coordinate, fit_indices):
    values = curve[coordinate][1]
    means = values[fit_indices].mean(axis=0)
    if np.any(means <= 0):
        raise RuntimeError("Nonpositive calibration mean")
    anchor_u, anchor_lambda = coordinate_at_rfft_anchor(curve, coordinate, means)
    u = curve[coordinate][0]
    from analyze_review3_law import DOMAIN, U_REF, integrated_base
    predicted = np.exp(anchor_lambda + integrated_base(u, fit["theta"], "one_power")
                       - integrated_base(anchor_u, fit["theta"], "one_power"))
    u_rfft = curve["rfft"][0]
    selected = ((u_rfft >= DOMAIN[0]) & (u_rfft <= DOMAIN[1])
                & ~np.isclose(u_rfft, U_REF, rtol=0.0, atol=1e-10))
    return {"selected": selected, "u": u_rfft[selected], "predicted": predicted[selected],
            "anchor_u_coordinate": anchor_u, "anchor_log_lambda_fit_images": anchor_lambda}


def observed(curve, coordinate, indices, selected):
    return curve[coordinate][1][indices].mean(axis=0)[selected]


def safe_error(u, observed_values, predicted):
    observed_values = np.asarray(observed_values, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error = predicted - observed_values
    positive = bool(np.all(observed_values > 0))
    relative = error / observed_values if positive else None
    return {"n": int(observed_values.size), "u": np.asarray(u).tolist(),
            "observed": observed_values.tolist(), "predicted": predicted.tolist(),
            "mae_nats": float(np.mean(np.abs(error))),
            "rmse_nats": float(np.sqrt(np.mean(error ** 2))),
            "relative_rmse": float(np.sqrt(np.mean(relative ** 2))) if positive else None,
            "median_absolute_relative_error": float(np.median(np.abs(relative))) if positive else None,
            "log_rmse": float(np.sqrt(np.mean(np.log(predicted / observed_values) ** 2))) if positive else None,
            "max_absolute_relative_error": float(np.max(np.abs(relative))) if positive else None,
            "nonpositive_mean_points": int(np.sum(observed_values <= 0))}


def pooled_safe(rows):
    return safe_error(np.concatenate([np.asarray(row["u"]) for row in rows]),
                      np.concatenate([np.asarray(row["observed"]) for row in rows]),
                      np.concatenate([np.asarray(row["predicted"]) for row in rows]))


def evaluate(fit, curves, coordinate, fit_indices, test_indices):
    if fit is None:
        return None
    per_shape = {}
    predictors = {}
    for shape, curve in curves.items():
        try:
            prediction = predictor(fit, curve, coordinate, fit_indices)
            obs = observed(curve, coordinate, test_indices, prediction["selected"])
            per_shape[shape] = safe_error(prediction["u"], obs, prediction["predicted"])
            predictors[shape] = prediction
        except RuntimeError as error:
            per_shape[shape] = {"error": str(error)}
    valid = [value for value in per_shape.values() if "error" not in value]
    if not valid:
        return {"per_shape": per_shape, "error": "No valid mean curve"}
    pooled = pooled_safe(valid)
    shape_errors = np.asarray([value["relative_rmse"] for value in valid
                               if value["relative_rmse"] is not None])
    distribution = None if not len(shape_errors) else {
        "count": len(shape_errors), "min": float(shape_errors.min()),
        "q25": float(np.percentile(shape_errors, 25)), "median": float(np.median(shape_errors)),
        "q75": float(np.percentile(shape_errors, 75)), "max": float(shape_errors.max()),
        "mean": float(shape_errors.mean())}
    return {"per_shape": per_shape, "pooled": pooled, "shape_distribution": distribution,
            "predictors": predictors}


def bootstrap(curves, coordinate, test_indices, predictors, count=2000):
    rng = np.random.default_rng(20261224)
    shape_names = list(predictors)
    pooled_values, per_shape = [], {shape: [] for shape in shape_names}
    excluded = 0
    for _ in range(count):
        indices = np.asarray(test_indices)[rng.integers(0, len(test_indices), size=len(test_indices))]
        rows = []
        nonpositive = False
        for shape in shape_names:
            prediction = predictors[shape]
            obs = observed(curves[shape], coordinate, indices, prediction["selected"])
            if np.any(obs <= 0):
                nonpositive = True
                continue
            row = error_summary(prediction["u"], obs, prediction["predicted"])
            rows.append(row)
            per_shape[shape].append(row["relative_rmse"])
        if nonpositive:
            excluded += 1
        else:
            pooled_values.append(pooled_error(rows)["relative_rmse"])
    return {"replicates_requested": count, "seed": 20261224,
            "unit": "test images only; exponent and fitting-image anchors fixed",
            "excluded_nonpositive_replicates": excluded,
            "pooled_relative_rmse95": np.percentile(pooled_values, [2.5, 97.5]).tolist()
                                      if pooled_values else None,
            "per_shape_relative_rmse95": {shape: np.percentile(values, [2.5, 97.5]).tolist()
                                          if values else None for shape, values in per_shape.items()}}


def without_predictors(entry):
    return {key: value for key, value in entry.items() if key != "predictors"}


def bsds_strata(test_indices):
    images = torch.load(os.path.join(PROJ, "data", "bsds300_real_test_64.pt"), map_location="cpu")
    luminance = (images[:, 0] * .299 + images[:, 1] * .587 + images[:, 2] * .114).numpy()
    power = np.abs(np.fft.fft2(luminance, axes=(-2, -1))) ** 2
    power[:, 0, 0] = 0.0
    frequency = np.fft.fftfreq(64) * 64
    x, y = np.meshgrid(frequency, frequency, indexing="ij")
    radius = np.sqrt(x ** 2 + y ** 2)
    radius /= radius.max()
    centroid = (power * radius).sum(axis=(-2, -1)) / power.sum(axis=(-2, -1))
    groups = {}
    for name, indices in zip(("low", "medium", "high"), np.array_split(np.argsort(centroid), 3)):
        selected = np.asarray([index for index in test_indices if index in set(indices.tolist())])
        groups[name] = {"all_image_indices": indices.tolist(), "test_image_indices": selected.tolist(),
                        "definition": "tertile of AC radial spectral centroid of luminance; not semantic labels"}
    return groups, centroid


def subgroup_analysis(curves, coordinate, test_indices, predictors, groups):
    output = {}
    for name, indices in groups.items():
        indices = np.asarray(indices, dtype=int)
        if not len(indices):
            output[name] = {"n_test_images": 0, "error": "No test images in group"}
            continue
        rows = []
        for shape, prediction in predictors.items():
            obs = observed(curves[shape], coordinate, indices, prediction["selected"])
            if np.any(obs <= 0):
                continue
            rows.append(error_summary(prediction["u"], obs, prediction["predicted"]))
        output[name] = {"n_test_images": len(indices),
                        "pooled": pooled_error(rows) if rows else None,
                        "excluded_nonpositive_shapes": len(predictors) - len(rows)}
    return output


def main():
    loaded = {name: load_dataset(filename) for name, filename in DATASETS.items()}
    fits = {}
    evaluations = {}
    for dataset, (raw, curves) in loaded.items():
        fit_indices = np.asarray(raw["cfg"]["fit_indices"])
        test_indices = np.asarray(raw["cfg"]["test_indices"])
        fits[dataset], evaluations[dataset] = {}, {}
        for coordinate in ("rfft", "full"):
            half_fit, half_failure = safe_fit(curves, coordinate, fit_indices)
            full_fit, full_failure = safe_fit(curves, coordinate, np.arange(100))
            within = evaluate(half_fit, curves, coordinate, fit_indices, test_indices)
            fits[dataset][coordinate] = {"fit_50": half_fit, "fit_50_failure": half_failure,
                                         "fit_100": full_fit, "fit_100_failure": full_failure}
            evaluations[dataset][coordinate] = within
    output = {"cfg": {"criteria": __doc__, "analysis": "frozen real-image judge",
                      "script_sha256": sha256(__file__)},
              "by_dataset": {}, "cross_dataset": {}, "subgroups": {}}
    for dataset, (raw, curves) in loaded.items():
        entry = {"fit_indices": raw["cfg"]["fit_indices"], "test_indices": raw["cfg"]["test_indices"],
                 "coordinates": {}}
        for coordinate in ("rfft", "full"):
            within = evaluations[dataset][coordinate]
            item = dict(fits[dataset][coordinate])
            if within is not None:
                item["heldout"] = without_predictors(within)
                item["bootstrap"] = bootstrap(curves, coordinate, raw["cfg"]["test_indices"],
                                              within["predictors"])
            entry["coordinates"][coordinate] = item
        output["by_dataset"][dataset] = entry
    for target, (raw, curves) in loaded.items():
        output["cross_dataset"][target] = {}
        for source in DATASETS:
            if source == target:
                continue
            output["cross_dataset"][target][source] = {}
            for coordinate in ("rfft", "full"):
                fit = fits[source][coordinate]["fit_50"]
                transferred = evaluate(fit, curves, coordinate, raw["cfg"]["fit_indices"],
                                       raw["cfg"]["test_indices"])
                item = {"source_fit_50": fit}
                if transferred is not None:
                    item["heldout"] = without_predictors(transferred)
                    item["bootstrap"] = bootstrap(curves, coordinate, raw["cfg"]["test_indices"],
                                                  transferred["predictors"])
                output["cross_dataset"][target][source][coordinate] = item
    raw, curves = loaded["cifar10"]
    within = evaluations["cifar10"]["rfft"]
    if within is not None:
        provenance = json.load(open(os.path.join(RESULTS, "cifar100_test_manifest.json")))
        labels = provenance["records"]
        class_groups = {str(label): [index for index in raw["cfg"]["test_indices"]
                                    if labels[index]["label"] == label] for label in range(10)}
        output["subgroups"]["cifar10_classes"] = subgroup_analysis(
            curves, "rfft", raw["cfg"]["test_indices"], within["predictors"], class_groups)
        output["subgroups"]["cifar10_class_names"] = {
            str(label): provenance["records"][label * 10]["class_name"] for label in range(10)}
    raw, curves = loaded["bsds"]
    within = evaluations["bsds"]["rfft"]
    groups, centroids = bsds_strata(raw["cfg"]["test_indices"])
    if within is not None:
        output["subgroups"]["bsds_spectral_strata"] = subgroup_analysis(
            curves, "rfft", raw["cfg"]["test_indices"], within["predictors"],
            {name: group["test_image_indices"] for name, group in groups.items()})
    output["subgroups"]["bsds_spectral_strata_definitions"] = groups
    output["subgroups"]["bsds_spectral_centroids"] = centroids.tolist()
    output["source_sha256"] = {name: sha256(os.path.join(RESULTS, filename))
                               for name, filename in DATASETS.items()}
    destination = os.path.join(RESULTS, "review5_real_scaling_analysis.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    for dataset in DATASETS:
        for coordinate in ("rfft", "full"):
            entry = output["by_dataset"][dataset]["coordinates"][coordinate]
            print("[real]", dataset, coordinate, "fit50",
                  None if entry["fit_50"] is None else entry["fit_50"]["theta"],
                  "heldout", entry.get("heldout", {}).get("pooled"), flush=True)
    print("[saved]", destination, flush=True)


if __name__ == "__main__":
    main()
