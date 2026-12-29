r"""Review-3 spectral-shape descriptors from stored curves; CPU only, no new measurements.

Criteria fixed on 2026-11-17 before executing this analysis. This is explicitly post-hoc:
D1: fit shared b_inf,A,q on the seven N=120 smooth physical references. Calibrate each
    shape's integrated factor at u_ref=0.4 using its measured curve. Analyse log M relative
    to the geometric mean of those seven references. Do not confuse this with frozen C(u).
D2: use the eight physical references, W1/W4/B1/M2, dense W8/TK50 (14 shapes). The repeated
    W2 construction control is reported separately and not counted as a new independent shape.
    Reconstruct spectra with the same kernel/gate implementations as the original sweeps.
D3: test only these predeclared descriptors: attenuation-weighted radial centroid, radial
    second moment, radial coefficient of variation, 10--90% transition width tw_lev,
    tw_od=tw_lev/dynamic_range, transition-centre radius, RMS anisotropy, passband fraction
    g2>=0.99 and stopband fraction g2<=0.01. Report Spearman association with log M and
    leave-one-shape-category-out linear-prediction RMSE. Categories are Gaussian, defocus,
    Airy, motion, Weibull, Butterworth, two-scale, Tukey and ideal low-pass. Do not select a
    new scalar by scanning extra features, and do not infer causation from an association.
D4: use the B-group lp/hp/bp gates as a separate controlled band-position diagnostic.
    Reconstruct each gate from its stored radius, evaluate M only where the measured values
    needed for calibration are positive, and count every exclusion. No positivity clipping.
D5: repeat descriptor associations with the dense direct-fit exponent as a sensitivity check.
    Neither exponent is claimed universal; sparse shape-level regressions are exploratory and
    do not establish a unified shape mechanism or an arbitrary-shape predictor.

Run: ./venv2/bin/python repro/analyze_review3_shape.py
"""

import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
import hunt_descriptor as descriptor
from analyze_review2 import full_coordinate
from analyze_review3_law import (DOMAIN, EXTERNAL, SMOOTH, U_REF, dense_curves,
                                 fit_integrated, integrated_base, log_interpolate,
                                 name_of, new_curves, physical_curves)
from sweep_profile_shape import ideal_profile


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category(key):
    if isinstance(key, tuple):
        return {"gaussian": "Gaussian", "defocus": "defocus", "airy": "Airy",
                "motion": "motion", "lowpass": "ideal low-pass"}[key[0]]
    if key.startswith("W"):
        return "Weibull"
    if key.startswith("B"):
        return "Butterworth"
    if key.startswith("M"):
        return "two-scale"
    if key.startswith("TK"):
        return "Tukey"
    raise ValueError(key)


def raw_spectrum(key, physical, new):
    radius = descriptor.halfplane()
    if isinstance(key, tuple):
        return descriptor.real_g2(*key)
    rows = [row for row in new["rows"] if row["meta"]["fid"] == key]
    if rows:
        meta = rows[0]["meta"]
        return descriptor.make_profile(meta["kind"], float(meta["par"]),
                                       float(meta["scale"]), radius)
    for filename in ("sweep_bdense_n120.json", "sweep_blow_n120.json"):
        with open(os.path.join(RESULTS, filename)) as handle:
            for row in json.load(handle)["rows"]:
                if row["meta"]["fid"] == key and abs(row["meta"]["beta"] - 1.0) < 1e-12:
                    return full_coordinate(row)[1]
    raise KeyError(key)


def features(power):
    radius = descriptor.halfplane()
    attenuation = 1.0 - power
    scaled = attenuation * (0.60 / float(attenuation.mean()))
    d = descriptor.descriptors(scaled, radius)
    centroid = float((radius * attenuation).sum() / attenuation.sum())
    second = float((radius ** 2 * attenuation).sum() / attenuation.sum())
    variance = max(0.0, second - centroid ** 2)
    dynamic = (d["_amax"] - d["_amin"]) / float(scaled.mean())
    return {"radial_centroid": centroid, "radial_second_moment": second,
            "radial_cv": math.sqrt(variance) / centroid,
            "tw_lev": float(d["tw_lev"]), "tw_od": float(d["tw_lev"] / dynamic),
            "transition_centre": float(d.get("_r50", np.nan)),
            "anisotropy": float(d["aniso"]),
            "passband_99_fraction": float((power >= 0.99).mean()),
            "stopband_01_fraction": float((power <= 0.01).mean())}


def transforms(key, value):
    if key in {"radial_centroid", "radial_second_moment", "tw_lev", "tw_od",
               "transition_centre"}:
        return math.log(value) if value > 0 else np.nan
    return value


def regression_summary(rows, key):
    associations = []
    predictions = []
    for row in rows:
        x = transforms(key, row["descriptors"][key])
        if not np.isfinite(x):
            continue
        associations.append((x, row["log_m_relative"]))
        predictions.append({"category": row["category"], "name": row["name"],
                            "x": x, "y": row["log_m_relative"]})
    output = {"finite_shapes": len(associations)}
    if len(associations) >= 3:
        x, y = np.asarray(associations).T
        output["spearman"] = float(spearmanr(x, y).statistic)
        rng = np.random.default_rng(20261124)
        permuted = np.asarray([spearmanr(x, rng.permutation(y)).statistic for _ in range(10000)])
        output["spearman_permutation_p_two_sided"] = float(
            (1 + np.sum(np.abs(permuted) >= abs(output["spearman"]))) / (len(permuted) + 1))
        output["permutation_replicates"] = len(permuted)
        output["permutation_seed"] = 20261124
        design = np.column_stack((np.ones(len(x)), x))
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        output["in_sample_log_rmse"] = float(np.sqrt(np.mean((design @ coefficients - y) ** 2)))
    errors = []
    for held in sorted({row["category"] for row in predictions}):
        train = [row for row in predictions if row["category"] != held]
        test = [row for row in predictions if row["category"] == held]
        if len(train) < 3:
            continue
        design = np.asarray([[1.0, row["x"]] for row in train])
        targets = np.asarray([row["y"] for row in train])
        coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
        for row in test:
            errors.append({"name": row["name"], "category": held,
                           "error": float(coefficients[0] + coefficients[1] * row["x"] - row["y"])})
    output["leave_category_out_errors"] = errors
    output["leave_category_out_log_rmse"] = (float(np.sqrt(np.mean(
        [row["error"] ** 2 for row in errors]))) if errors else None)
    return output


def main():
    physical = physical_curves()
    new = new_curves()
    with open(os.path.join(RESULTS, "sweep_law_n120.json")) as handle:
        new_raw = json.load(handle)
    primary = fit_integrated({key: physical[key] for key in SMOOTH})
    dense_fit = fit_integrated(dense_curves(__import__("analyze_review2").load_dense()))
    curves = {key: physical[key] for key in physical}
    curves.update({key: new[key] for key in EXTERNAL})
    for filename in ("sweep_bdense_n120.json", "sweep_blow_n120.json"):
        with open(os.path.join(RESULTS, filename)) as handle:
            raw = json.load(handle)
        for key in ("W8", "TK50"):
            rows = [row for row in raw["rows"] if row["meta"]["fid"] == key]
            if not rows:
                continue
            rows.sort(key=lambda row: -float(row["kunif"]))
            if key in curves:
                continue
            curves[key] = (np.asarray([1.0 - float(row["kunif"]) for row in rows]),
                           np.stack([np.asarray(row["lam_per_img"]) for row in rows], axis=1))
    raw_coordinates = {}
    for filename in ("sweep_pshape_n120_A.json", "sweep_pshape_n120_BCV.json",
                     "sweep_law_n120.json", "sweep_bdense_n120.json", "sweep_blow_n120.json"):
        with open(os.path.join(RESULTS, filename)) as handle:
            for record in json.load(handle)["rows"]:
                meta = record["meta"]
                key = ((meta["family"], float(meta["theta"])) if "family" in meta
                       else meta.get("fid"))
                if key in curves and abs(float(meta["beta"]) - 1.0) < 1e-12:
                    raw_coordinates[key] = 1.0 - float(record["kunif"])
    rows = []
    reference_logs = []
    for key, (u, values) in curves.items():
        means = values.mean(axis=0)
        power = raw_spectrum(key, physical, new_raw)
        stored_u = raw_coordinates[key]
        if abs(float(power.mean()) - stored_u) > 1e-10:
            raise RuntimeError("Reconstructed raw spectrum/u mismatch for " + name_of(key))
        log_m = log_interpolate(u, means) - float(integrated_base(U_REF, primary["theta"], "one_power"))
        if key in SMOOTH:
            reference_logs.append(log_m)
        rows.append({"name": name_of(key), "category": category(key),
                     "log_m_absolute_at_u_ref": log_m,
                     "descriptors": features(power)})
    centre = float(np.mean(reference_logs))
    for row in rows:
        row["log_m_relative"] = row["log_m_absolute_at_u_ref"] - centre
        row["m_relative"] = math.exp(row["log_m_relative"])
        row["log_m_dense_exponent_relative"] = (
            row["log_m_absolute_at_u_ref"] - centre
            + float(integrated_base(U_REF, primary["theta"], "one_power"))
            - float(integrated_base(U_REF, dense_fit["theta"], "one_power")))
    descriptor_names = list(rows[0]["descriptors"])
    output = {"cfg": {"date": "2026-11-17", "analysis": "post-hoc review3; no new measurements",
                      "n_shapes": len(rows), "u_ref": U_REF, "criteria": __doc__,
                      "script_sha256": sha256(__file__)},
              "shared_exponent_from_seven_references": primary["parameters"],
              "dense_exponent_sensitivity": dense_fit["parameters"], "shapes": rows,
              "descriptor_tests": {key: regression_summary(rows, key) for key in descriptor_names},
              "dense_exponent_spearman": {}}
    for key in descriptor_names:
        x, y = [], []
        for row in rows:
            feature = row["descriptors"][key]
            if np.isfinite(feature):
                x.append(feature)
                y.append(row["log_m_dense_exponent_relative"])
        output["dense_exponent_spearman"][key] = float(spearmanr(x, y).statistic)
    band_rows = []
    with open(os.path.join(RESULTS, "sweep_pshape_n120_BCV.json")) as handle:
        raw = json.load(handle)
    for record in raw["rows"]:
        if record.get("part") != "B":
            continue
        meta = record["meta"]
        radius = descriptor.halfplane()
        attenuation, info = ideal_profile(meta["kind"], radius, float(meta["K"]) * radius.size)
        power = 1.0 - attenuation
        if abs(float(power.mean()) - (1.0 - float(record["kunif"]))) > 1e-10:
            raise RuntimeError("D4 gate reconstruction mismatch")
        candidates = [other for other in raw["rows"]
                      if other.get("part") == "B" and other["meta"]["kind"] == meta["kind"]]
        candidates.sort(key=lambda other: float(other["kunif"]))
        us = np.asarray([1.0 - float(other["kunif"]) for other in candidates])
        means = np.asarray([float(other["lam_mean"]) for other in candidates])
        entry = {"kind": meta["kind"], "K": float(meta["K"]),
                 "u": 1.0 - float(record["kunif"]),
                 "radial_centroid": float((radius * attenuation).sum() / attenuation.sum()),
                 "lambda": float(record["lam_mean"]), "m_relative": None,
                 "exclusion": None}
        if np.min(us) > U_REF or np.max(us) < U_REF:
            entry["exclusion"] = "no measured bracket around u_ref"
        else:
            lower = int(np.flatnonzero(us <= U_REF)[-1])
            upper = int(np.flatnonzero(us >= U_REF)[0])
            selected = sorted({lower, upper})
            entry["calibration_u"] = us[selected].tolist()
            entry["calibration_lambda"] = means[selected].tolist()
            if np.any(means[selected] <= 0):
                entry["exclusion"] = "non-positive value needed for u_ref calibration"
            else:
                log_m = log_interpolate(us[selected], means[selected]) - float(integrated_base(
                    U_REF, primary["theta"], "one_power"))
                entry["m_relative"] = math.exp(log_m - centre)
        band_rows.append(entry)
    output["controlled_band_position"] = {
        "rows": band_rows, "excluded": sum(row["exclusion"] is not None for row in band_rows),
        "total": len(band_rows)}
    sources = ["sweep_pshape_n120_A.json", "sweep_pshape_n120_BCV.json",
               "sweep_law_n120.json", "sweep_bdense_n120.json", "sweep_blow_n120.json"]
    output["source_sha256"] = {name: sha256(os.path.join(RESULTS, name)) for name in sources}
    path = os.path.join(RESULTS, "review3_shape_descriptors.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    for row in rows:
        print("[shape]", row["name"], "M", row["m_relative"],
              "centroid", row["descriptors"]["radial_centroid"],
              "tw", row["descriptors"]["tw_lev"],
              "aniso", row["descriptors"]["anisotropy"])
    for key, result in output["descriptor_tests"].items():
        print("[descriptor]", key, "rho", result.get("spearman"),
              "category-CV logRMSE", result["leave_category_out_log_rmse"])
    print("[controlled band]", output["controlled_band_position"]["excluded"], "/",
          len(band_rows), "excluded; no positivity clipping")
    print("[saved]", path)


if __name__ == "__main__":
    main()
