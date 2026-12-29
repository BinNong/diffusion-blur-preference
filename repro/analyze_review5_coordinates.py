r"""Review-5 coordinate sensitivity on unchanged review-3/4 measurements; CPU only.

Refit the direct one_power model with both unweighted rFFT and conjugate-complete full-grid
coordinates on exactly the same stored Lambda rows. Preserve each shape's rFFT-u0=.4 calibration
operator, using log-log interpolation when needed, and evaluate the identical non-anchor rows.
When interpolation is necessary, both bracketing measurements are calibration sources and are
excluded; an interpolated log full-grid coordinate is exponentiated before prediction. The
post-measurement correction audit checks that exact-anchor results and raw hashes are unchanged.
Reproduce the original rFFT direct dense fit to 1e-6 and original R4 pooled error to 2e-9 before
interpreting full-grid results. This is a post-hoc sensitivity analysis, not a new independent
shape test or a resolution-invariance certificate. Raw measurements are never modified.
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
from analyze_review3_law import (DOMAIN, EXTERNAL, SMOOTH, U_REF, error_summary, fit_integrated,
                                 integrated_base, log_interpolate, name_of, pooled_error)
from analyze_review4_final import FAMILIES as R4
from review5_operators import coordinates
from hunt_descriptor import real_g2
from sweep_law_test import halfplane, make_profile

FILES = ["sweep_pshape_n120_A.json", "sweep_pshape_n120_BCV.json",
         "sweep_law_n120.json", "review4_final_test.json"]
DENSE_FILES = ["sweep_bdense_n120.json", "sweep_blow_n120.json"]
DENSE = ["W2", "W8", "TK50"]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def category(shape):
    if "/" in shape:
        return shape.split("/")[0]
    return {"W1": "Weibull", "W4": "Weibull", "B1": "Butterworth", "M2": "two-scale",
            "R4C": "cosine-power", "R4E": "exponential-rational",
            "R4G": "Gompertz", "R4S": "compact-smoothstep",
            "W2": "Weibull", "W8": "Weibull", "TK50": "Tukey"}.get(shape, shape)


def spectrum(meta):
    if "family" in meta:
        reference = real_g2(meta["family"], float(meta["theta"]))
        shape = name_of((meta["family"], float(meta["theta"])))
    else:
        reference = make_profile(meta["kind"], float(meta["par"]), float(meta["scale"]), halfplane())
        shape = meta["fid"]
    beta = float(meta["beta"])
    return shape, (1.0 - beta) + beta * reference


def assemble(raw_files, wanted, dense=False):
    profiles = {}
    for filename in raw_files:
        with open(os.path.join(RESULTS, filename)) as handle:
            raw = json.load(handle)
        if raw["cfg"]["nimg"] != 120 or raw["cfg"]["t"] != .002:
            raise RuntimeError("Wrong stored image/noise configuration")
        for row in raw["rows"]:
            meta = row["meta"]
            if "family" not in meta and meta.get("fid") not in wanted:
                continue
            shape, power = spectrum(meta)
            if shape not in wanted:
                continue
            u_rfft, u_full = coordinates(power)
            if abs(u_rfft - (1.0 - float(row["kunif"]))) > 1e-10:
                raise RuntimeError("Reconstructed rFFT coordinate mismatch for " + shape)
            values = np.asarray(row["lam_per_img"], dtype=np.float64)
            if values.shape != (120,) or not np.isfinite(values).all():
                raise RuntimeError("Missing/nonfinite per-image values for " + shape)
            key = round(u_rfft, 4 if dense else 12)
            entry = (u_rfft, u_full, values)
            profiles.setdefault(shape, {})[key] = entry
    curves = {}
    for shape in wanted:
        entries = list(profiles.get(shape, {}).values())
        if len(entries) != (20 if dense else 6):
            raise RuntimeError("Wrong operator count for " + shape)
        entries.sort(key=lambda item: item[0])
        curves[shape] = {
            "rfft": (np.asarray([entry[0] for entry in entries]),
                     np.stack([entry[2] for entry in entries], axis=1)),
            "full": (np.asarray([entry[1] for entry in entries]),
                     np.stack([entry[2] for entry in entries], axis=1)),
            "category": category(shape)}
    return curves


def load_existing():
    standard = assemble(FILES, [name_of(key) for key in SMOOTH] + EXTERNAL + R4)
    dense = assemble(DENSE_FILES, DENSE, dense=True)
    return standard, dense


def rfft_calibration(curve, coordinate, means):
    u_rfft = np.asarray(curve["rfft"][0], dtype=np.float64)
    anchor_lambda = log_interpolate(u_rfft, means, U_REF)
    exact = np.isclose(u_rfft, U_REF, rtol=0.0, atol=1e-10)
    used = np.zeros(u_rfft.size, dtype=bool)
    if exact.any():
        index = int(np.flatnonzero(exact)[0])
        anchor_u = U_REF if coordinate == "rfft" else float(curve[coordinate][0][index])
        used[index] = True
        return anchor_u, anchor_lambda, used
    order = np.argsort(u_rfft)
    log_u = np.log(u_rfft[order])
    upper = int(np.searchsorted(log_u, math.log(U_REF)))
    if upper == 0 or upper == len(order):
        raise ValueError("The rFFT calibration target is outside the measured bracket")
    used[order[[upper - 1, upper]]] = True
    if coordinate == "rfft":
        return U_REF, anchor_lambda, used
    log_coordinate = np.interp(math.log(U_REF), log_u, np.log(curve[coordinate][0][order]))
    return float(np.exp(log_coordinate)), anchor_lambda, used


def coordinate_at_rfft_anchor(curve, coordinate, means):
    anchor_u, anchor_lambda, _ = rfft_calibration(curve, coordinate, means)
    return anchor_u, anchor_lambda


def predict(fit, curve, coordinate, indices=None):
    values = curve[coordinate][1]
    means = values.mean(axis=0) if indices is None else values[indices].mean(axis=0)
    anchor_u, anchor_lambda, calibration_used = rfft_calibration(curve, coordinate, means)
    u = curve[coordinate][0]
    predicted = np.exp(anchor_lambda + integrated_base(u, fit["theta"], "one_power")
                       - integrated_base(anchor_u, fit["theta"], "one_power"))
    u_rfft = curve["rfft"][0]
    selected = ((u_rfft >= DOMAIN[0]) & (u_rfft <= DOMAIN[1]) & ~calibration_used)
    result = error_summary(u_rfft[selected], means[selected], predicted[selected])
    result.update({"anchor_u_coordinate": anchor_u,
                   "anchor_log_lambda": anchor_lambda,
                   "calibration_operator_indices": np.flatnonzero(calibration_used).tolist(),
                   "calibration_interpolated": bool(calibration_used.sum() == 2)})
    return result


def evaluate(curves, dense):
    output = {}
    smooth_names = [name_of(key) for key in SMOOTH]
    for coordinate in ("rfft", "full"):
        dense_train = {shape: dense[shape][coordinate] for shape in DENSE}
        physical_train = {shape: curves[shape][coordinate] for shape in smooth_names}
        dense_fit = fit_integrated(dense_train, model="one_power")
        reference_fit = fit_integrated(physical_train, model="one_power")
        entry = {"dense_fit": dense_fit, "reference_fit": reference_fit,
                 "validation": {}, "final_test": {}}
        for shape in EXTERNAL + R4:
            result = predict(reference_fit, curves[shape], coordinate)
            entry["validation" if shape in EXTERNAL else "final_test"][shape] = result
        entry["pooled_validation"] = pooled_error(list(entry["validation"].values()))
        entry["pooled_final_test"] = pooled_error(list(entry["final_test"].values()))
        output[coordinate] = entry
    return output


def main():
    curves, dense = load_existing()
    result = evaluate(curves, dense)
    expected = np.asarray([-.757860, -7.502125, 3.566188])
    observed = np.asarray(result["rfft"]["dense_fit"]["theta"])
    if np.max(np.abs(observed - expected)) > 2e-6:
        raise RuntimeError("Original direct dense fit was not reproduced")
    original_pooled = json.load(open(os.path.join(RESULTS, "review4_final_analysis.json")))["pooled"]
    new_pooled = result["rfft"]["pooled_final_test"]
    if abs(original_pooled["relative_rmse"] - new_pooled["relative_rmse"]) > 2e-9:
        raise RuntimeError("Original R4 prediction was not reproduced")
    output = {"cfg": {"criteria": __doc__, "analysis": "post-hoc coordinate sensitivity",
                      "script_sha256": sha256(__file__)},
              "coordinate_difference": {
                  shape: {"min_rfft_minus_full": float(np.min(curve["rfft"][0] - curve["full"][0])),
                          "max_rfft_minus_full": float(np.max(curve["rfft"][0] - curve["full"][0]))}
                  for shape, curve in curves.items()},
              "fits": result,
              "source_sha256": {name: sha256(os.path.join(RESULTS, name))
                                for name in FILES + DENSE_FILES}}
    destination = os.path.join(RESULTS, "review5_coordinate_analysis.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    for coordinate in ("rfft", "full"):
        entry = result[coordinate]
        print("[coordinate]", coordinate, "dense", entry["dense_fit"]["theta"],
              "references", entry["reference_fit"]["theta"],
              "validation", entry["pooled_validation"]["relative_rmse"],
              "final", entry["pooled_final_test"]["relative_rmse"], flush=True)
    print("[saved]", destination, flush=True)


if __name__ == "__main__":
    main()
