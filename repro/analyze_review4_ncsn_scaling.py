r"""Offline judge for frozen review-4 NCSN++ scaling; no model-form selection.

Require 18000 finite rows from 100 images, 15 shapes, six operators and sigma=.01/.20. Fit the
one_power arithmetic-mean integrated curve separately at each noise level on seven smooth
physical references. W1/W4/B1/M2 remain validation and R4C/R4E/R4G/R4S remain final test.
Report per-shape one-point calibrated errors, pooled errors, exponent drift and the finite-
difference sign of b(u) on the fit grid. Positive means are required for log fitting; failures
are reported rather than clipped. These are training-distribution native-256 results only.
"""
import hashlib
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import (DOMAIN, SMOOTH, U_REF, error_summary, exponent, fit_integrated,
                                 integrated_base, log_interpolate, name_of, pooled_error)

VALIDATION = ["W1", "W4", "B1", "M2"]
FINAL = ["R4C", "R4E", "R4G", "R4S"]
SHAPES = [name_of(key) for key in SMOOTH] + VALIDATION + FINAL


def main():
    path = os.path.join(RESULTS, "review4_ncsn_scaling.json")
    with open(path) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or len(raw["rows"]) != 18000:
        raise RuntimeError("Expected 18000 complete NCSN++ scaling rows")
    output = {"cfg": {"criteria": __doc__, "source": os.path.basename(path),
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "by_sigma": {}}
    for sigma in [.01, .2]:
        rows = [row for row in raw["rows"] if row["sigma"] == sigma]
        curves = {}
        for shape_index, shape in enumerate(SHAPES):
            selected = [row for row in rows if shape_index * 6 <= row["op_index"] < (shape_index + 1) * 6]
            if len(selected) != 600:
                raise RuntimeError("Wrong shape/image count for " + shape)
            by_operator = []
            for op_index in range(shape_index * 6, (shape_index + 1) * 6):
                values = [row for row in selected if row["op_index"] == op_index]
                if len(values) != 100:
                    raise RuntimeError("Wrong image count")
                by_operator.append((values[0]["u_rfft"],
                                    np.asarray([row["lambda"] for row in values])))
            by_operator.sort(key=lambda item: -item[0])
            curves[shape] = (np.asarray([item[0] for item in by_operator]),
                             np.stack([item[1] for item in by_operator], axis=1))
        fit = fit_integrated({shape: curves[shape] for shape in SHAPES[:7]}, model="one_power")
        entry = {"training_fit": fit, "validation": {}, "final_test": {}, "exponent_grid": {}}
        u_grid = np.linspace(DOMAIN[0], DOMAIN[1], 100)
        b_grid = exponent(u_grid, fit["theta"], "one_power")
        entry["exponent_grid"] = {"u": u_grid.tolist(), "b": b_grid.tolist(),
            "max_adjacent_increase": float(np.max(np.diff(b_grid))),
            "all_adjacent_nonincreasing": bool(np.all(np.diff(b_grid) <= 0))}
        for shape in VALIDATION + FINAL:
            u, values = curves[shape]
            means = values.mean(axis=0)
            if np.any(means <= 0):
                entry.setdefault("nonpositive_mean_shapes", []).append(shape)
                continue
            anchor = log_interpolate(u, means)
            predicted = np.exp(anchor + integrated_base(u, fit["theta"], "one_power"))
            selected = ((u >= DOMAIN[0]) & (u <= DOMAIN[1])
                        & ~np.isclose(u, U_REF, atol=1e-10))
            target = entry["validation"] if shape in VALIDATION else entry["final_test"]
            target[shape] = error_summary(u[selected], means[selected], predicted[selected])
        entry["pooled_validation"] = pooled_error(list(entry["validation"].values()))
        entry["pooled_final_test"] = pooled_error(list(entry["final_test"].values()))
        output["by_sigma"][str(sigma)] = entry
    output["parameter_drift_02_minus_01"] = (np.asarray(
        output["by_sigma"]["0.2"]["training_fit"]["theta"]) - np.asarray(
        output["by_sigma"]["0.01"]["training_fit"]["theta"])).tolist()
    output["source_sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    destination = os.path.join(RESULTS, "review4_ncsn_scaling_analysis.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[NCSN scaling]", json.dumps(output["by_sigma"], indent=1))
    print("[drift]", output["parameter_drift_02_minus_01"])
    print("[saved]", destination)


if __name__ == "__main__":
    main()
