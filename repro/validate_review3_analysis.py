"""Independent consistency guards for stored review-3 outputs; no new measurements."""

import hashlib
import json
import math
import os

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected, tolerance, label, checks):
    difference = abs(float(actual) - float(expected))
    if not difference <= tolerance:
        raise RuntimeError("%s: %.17g versus %.17g" % (label, actual, expected))
    checks.append({"check": label, "max_abs_difference": difference, "tolerance": tolerance})
    return difference


def main():
    with open(os.path.join(RESULTS, "review3_scaling_law.json")) as handle:
        law = json.load(handle)
    with open(os.path.join(RESULTS, "review3_shape_descriptors.json")) as handle:
        shape = json.load(handle)
    checks = []
    for result, script in ((law, "analyze_review3_law.py"),
                           (shape, "analyze_review3_shape.py")):
        expected = sha256(os.path.join(PROJ, "repro", script))
        if result["cfg"]["script_sha256"] != expected:
            raise RuntimeError("Script hash mismatch: " + script)
        for name, source_hash in result["source_sha256"].items():
            if sha256(os.path.join(RESULTS, name)) != source_hash:
                raise RuntimeError("Source hash mismatch: " + name)
    checks.append({"check": "script and all source SHA-256", "pass": True})
    for model, fit in law["direct_candidate_fits"].items():
        residual = np.asarray(fit["predicted_log_lambda"]) - fit["observed_log_lambda"]
        close(np.sqrt(np.mean(residual ** 2)), fit["log_rmse"], 1e-13,
              model + " log RMSE", checks)
        n, k = fit["n"], fit["k_including_variance"]
        sse = float(np.sum(residual ** 2))
        close(n * math.log(sse / n) + 2 * k, fit["aic"], 1e-9,
              model + " AIC", checks)
        close(n * math.log(sse / n) + math.log(n) * k, fit["bic"], 1e-9,
              model + " BIC", checks)
    bootstrap = law["image_bootstrap"]
    draws = np.asarray(bootstrap["draws"])
    if draws.shape != (2000, 3) or bootstrap["completed"] != 2000:
        raise RuntimeError("Bootstrap draw count/shape mismatch")
    for label, actual, expected in (("covariance", np.cov(draws, rowvar=False, ddof=1),
                                    bootstrap["covariance"]),
                                   ("correlation", np.corrcoef(draws, rowvar=False),
                                    bootstrap["correlation"])):
        difference = float(np.max(np.abs(actual - expected)))
        if difference > 1e-12:
            raise RuntimeError("Bootstrap " + label + " mismatch")
        checks.append({"check": "bootstrap " + label, "max_abs_difference": difference})
    primary = law["generalisation"]["one_power"]
    fit = primary["reference_fit"]
    parameters = fit["parameters"]
    with open(os.path.join(RESULTS, "sweep_law_n120.json")) as handle:
        raw = json.load(handle)
    for name in ("W1", "W4", "B1", "M2"):
        anchor = [row for row in raw["rows"] if row["meta"]["fid"] == name
                  and abs((1.0 - row["kunif"]) - 0.4) < 1e-10]
        if len(anchor) != 1:
            raise RuntimeError("External anchor missing or nonunique: " + name)
        anchor_log = math.log(anchor[0]["lam_mean"])
        prediction = primary["external"][name]
        if prediction["n"] != 4 or any(abs(u - 0.4) < 1e-10 for u in prediction["u"]):
            raise RuntimeError("Anchor was not held out of error metrics: " + name)
        for u, stored in zip(prediction["u"], prediction["predicted"]):
            expected = anchor_log + parameters["b_inf"] * math.log(u / 0.4)
            expected += parameters["A"] / parameters["q"] * (u ** parameters["q"] - 0.4 ** parameters["q"])
            close(math.log(stored), expected, 1e-10,
                  name + " independent integrated prediction", checks)
    observed, predicted = [], []
    for name in ("W1", "W4", "B1", "M2"):
        observed.extend(primary["external"][name]["observed"])
        predicted.extend(primary["external"][name]["predicted"])
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    error = predicted - observed
    relative = error / observed
    pooled = primary["pooled"]["four_external_shapes"]
    close(np.mean(np.abs(error)), pooled["mae_nats"], 1e-9, "External MAE", checks)
    close(np.sqrt(np.mean(error ** 2)), pooled["rmse_nats"], 1e-9,
          "External nats RMSE", checks)
    close(np.sqrt(np.mean(relative ** 2)), pooled["relative_rmse"], 1e-13,
          "External relative RMSE", checks)
    close(np.median(np.abs(relative)), pooled["median_absolute_relative_error"], 1e-13,
          "External median relative error", checks)
    if len(shape["shapes"]) != 14 or shape["cfg"]["n_shapes"] != 14:
        raise RuntimeError("Shape count is not the declared 14")
    if any(row["name"] == "W2" for row in shape["shapes"]):
        raise RuntimeError("Repeated W2 control was counted as a new shape")
    for row in shape["shapes"]:
        if not all(np.isfinite(value) for value in row["descriptors"].values()):
            raise RuntimeError("Non-finite descriptor on " + row["name"])
    band = shape["controlled_band_position"]
    if band["total"] != 12 or band["excluded"] != 12:
        raise RuntimeError("Signed-contrast exclusion accounting changed")
    if any(row["m_relative"] is not None for row in band["rows"]):
        raise RuntimeError("A non-positive calibration was clipped into log M")
    checks.append({"check": "14 shapes, no W2 duplicate, no positivity clipping", "pass": True})
    output = {"cfg": {"date": "2026-11-17", "validation": "review3 stored-output consistency",
                      "script_sha256": sha256(__file__)},
              "checks": checks, "pass": True}
    path = os.path.join(RESULTS, "review3_validation.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[PASS]", len(checks), "checks; saved", path)


if __name__ == "__main__":
    main()
