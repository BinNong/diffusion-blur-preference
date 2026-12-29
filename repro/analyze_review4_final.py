r"""Offline judge for the review-4 final shape test; no model selection or new measurements.

The protocol in sweep_law_test.py was frozen before R4C/R4E/R4G/R4S measurements. Require
120 images, six operators per shape, t=.002 and the exact one_power estimator selected on
W1/W4/B1/M2 validation shapes. Train only on seven smooth physical references. Calibrate each
final-test shape at u_ref=.4 by log interpolation and evaluate all other points in [.13,.86].
Report every shape separately and pooled errors. A 2000-replicate image bootstrap (seed 20261124)
recomputes each test-shape mean and calibration anchor, holding training and model form fixed;
it is image-sampling uncertainty, not shape-population or numerical uncertainty.
"""
import hashlib
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import (DOMAIN, SMOOTH, U_REF, error_summary, fit_integrated,
                                 integrated_base, log_interpolate, physical_curves, pooled_error)

FAMILIES = ["R4C", "R4E", "R4G", "R4S"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_test():
    with open(os.path.join(RESULTS, "review4_final_test.json")) as handle:
        raw = json.load(handle)
    if raw["cfg"]["nimg"] != 120 or raw["cfg"]["t"] != .002:
        raise RuntimeError("Wrong final-test image or noise configuration")
    curves = {}
    for family in FAMILIES:
        rows = [row for row in raw["rows"] if row["meta"]["fid"] == family]
        if len(rows) != 6 or any(len(row["lam_per_img"]) != 120 for row in rows):
            raise RuntimeError("Expected six 120-image operators for " + family)
        rows.sort(key=lambda row: -float(row["kunif"]))
        curves[family] = (np.asarray([1.0 - float(row["kunif"]) for row in rows]),
                          np.stack([np.asarray(row["lam_per_img"], dtype=np.float64)
                                    for row in rows], axis=1))
    return raw, curves


def predict(fit, curve, indices=None):
    u, values = curve
    means = values.mean(axis=0) if indices is None else values[indices].mean(axis=0)
    anchor = log_interpolate(u, means)
    predicted = np.exp(anchor + integrated_base(u, fit["theta"], "one_power"))
    selected = ((u >= DOMAIN[0]) & (u <= DOMAIN[1])
                & ~np.isclose(u, U_REF, atol=1e-10))
    return error_summary(u[selected], means[selected], predicted[selected])


def main():
    raw, curves = load_test()
    physical = physical_curves()
    fit = fit_integrated({key: physical[key] for key in SMOOTH}, model="one_power")
    if fit["model"] != "one_power" or len(fit["shapes"]) != 7:
        raise RuntimeError("Final-test model or training shapes changed")
    output = {"cfg": {"criteria": __doc__, "source": "review4_final_test.json",
                      "validation_shapes": ["W1", "W4", "B1", "M2"],
                      "final_test_shapes": FAMILIES, "model": "one_power",
                      "script_sha256": sha256(__file__)},
              "training_fit": fit, "per_shape": {}, "bootstrap": {}}
    for family, curve in curves.items():
        output["per_shape"][family] = predict(fit, curve)
    output["pooled"] = pooled_error(list(output["per_shape"].values()))
    rng = np.random.default_rng(20261124)
    for family, curve in curves.items():
        errors = []
        for _ in range(2000):
            indices = rng.integers(0, 120, size=120)
            result = predict(fit, curve, indices)
            errors.append([result["mae_nats"], result["rmse_nats"],
                           result["relative_rmse"], result["log_rmse"]])
        output["bootstrap"][family] = {
            "replicates": 2000, "seed": 20261124, "unit": "whole-image resampling",
            "mae_nats95": np.percentile(np.asarray(errors)[:, 0], [2.5, 97.5]).tolist(),
            "rmse_nats95": np.percentile(np.asarray(errors)[:, 1], [2.5, 97.5]).tolist(),
            "relative_rmse95": np.percentile(np.asarray(errors)[:, 2], [2.5, 97.5]).tolist(),
            "log_rmse95": np.percentile(np.asarray(errors)[:, 3], [2.5, 97.5]).tolist()}
    output["source_sha256"] = {name: sha256(os.path.join(RESULTS, name))
                               for name in ["review4_final_test.json", "sweep_pshape_n120_A.json",
                                            "sweep_pshape_n120_BCV.json"]}
    path = os.path.join(RESULTS, "review4_final_analysis.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[final test]", json.dumps(output["per_shape"], indent=1))
    print("[pooled]", output["pooled"])
    print("[saved]", path)


if __name__ == "__main__":
    main()
