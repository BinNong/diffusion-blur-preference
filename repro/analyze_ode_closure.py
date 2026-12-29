r"""Offline judge for the full-curve ODE closure; no new measurements.

Use N0--N4 in sweep_ode_closure.py, frozen before the sweep. Direct integrated fits are used
with equal-weight log residuals. Compare every solver with full-curve DOP853 1e-5 using the
same probe; retain the separate DOP853 1e-6 smoke comparison as three points on one image.
Aggregate 32 Rademacher replicates by K=1,4,16,32 prefixes and compare 8 Gaussian probes with
the first 8 Rademacher probes. Image sampling is not resampled here; these are numerical
variability summaries on four images, three shapes and t=.002, not joint population intervals.
"""

import hashlib
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import exponent, fit_integrated


def fit_row(row):
    fits = {}
    for family, operators in row["families"].items():
        u = np.asarray([item["u_rfft"] for item in operators])
        values = np.asarray([item["lambda"] for item in operators]).T
        if values.shape != (4, 20):
            raise RuntimeError("Expected four images and 20 operators")
        fits[family] = fit_integrated({family: (u, values)})
    parameters = np.mean([fits[family]["theta"] for family in fits], axis=0)
    return {"per_family": fits, "three_family_theta": parameters.tolist()}


def compare(reference, other):
    output = {}
    for family in reference["per_family"]:
        a = reference["per_family"][family]
        b = other["per_family"][family]
        y1 = np.asarray(a["observed_log_lambda"])
        y2 = np.asarray(b["observed_log_lambda"])
        ua = np.asarray(a["u"])
        ub = np.asarray(b["u"])
        if not np.array_equal(ua, ub):
            raise RuntimeError("Case u mismatch")
        ba = exponent(ua, a["theta"], "one_power")
        bb = exponent(ub, b["theta"], "one_power")
        output[family] = {
            "max_abs_lambda_difference_nats": float(np.max(np.abs(np.exp(y1) - np.exp(y2)))),
            "rms_lambda_difference_nats": float(np.sqrt(np.mean((np.exp(y1) - np.exp(y2)) ** 2))),
            "max_abs_direct_b_difference": float(np.max(np.abs(ba - bb))),
            "theta_difference": (np.asarray(b["theta"]) - a["theta"]).tolist()}
    output["three_family_theta_difference"] = (
        np.asarray(other["three_family_theta"]) - reference["three_family_theta"]).tolist()
    return output


def mean_case(rows, count):
    selected = rows[:count]
    output = {"families": {}}
    for family in selected[0]["families"]:
        output["families"][family] = []
        for index, operator in enumerate(selected[0]["families"][family]):
            output["families"][family].append({
                "u_rfft": operator["u_rfft"],
                "lambda": np.mean([row["families"][family][index]["lambda"]
                                    for row in selected], axis=0).tolist()})
    return output


def main():
    with open(os.path.join(RESULTS, "ode_closure.json")) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or raw["cfg"]["smoke"]:
        raise RuntimeError("Need the complete non-smoke ODE closure")
    rows = {row["case_id"]: row for row in raw["rows"]}
    if len(rows) != 43:
        raise RuntimeError("Expected 43 unique complete cases")
    fits = {case_id: fit_row(row) for case_id, row in rows.items()}
    reference_id = "dop853_probe0_tol1e-05"
    reference = fits[reference_id]
    output = {"cfg": {"criteria": __doc__, "source": "ode_closure.json",
                      "reference": reference_id, "script_sha256": hashlib.sha256(
                          open(__file__, "rb").read()).hexdigest()},
              "solver_comparisons": {}, "probe_prefixes": {}, "gaussian_comparison": {}}
    for case_id in ("rk45_probe0_tol1e-05", "rk45_probe0_tol1e-06", "rk4_512_probe0"):
        output["solver_comparisons"][case_id] = compare(reference, fits[case_id])
    rademacher = [rows["rk45_probe%d_tol1e-05" % repeat] for repeat in range(32)]
    prefix_fits = {}
    for count in (1, 4, 16, 32):
        fit = fit_row(mean_case(rademacher, count))
        prefix_fits[count] = fit
        output["probe_prefixes"][str(count)] = {
            "fit": fit, "difference_from_dop853": compare(reference, fit),
            "mean_fit_theta": fit["three_family_theta"]}
    per_probe_theta = np.asarray([fit_row(row)["three_family_theta"] for row in rademacher])
    output["rademacher_replicate_parameter_sd"] = {
        "mean_of_individual_fits": per_probe_theta.mean(axis=0).tolist(),
        "sd_of_individual_fits": per_probe_theta.std(axis=0, ddof=1).tolist(),
        "note": "Between-probe variability, not a confidence interval over images"}
    gaussian = [rows["rk45_probe%d_gaussian_tol1e-05" % repeat] for repeat in range(8)]
    gaussian_fit = fit_row(mean_case(gaussian, 8))
    output["gaussian_comparison"] = {
        "gaussian8_fit": gaussian_fit,
        "difference_from_rademacher8": compare(prefix_fits[8] if 8 in prefix_fits else fit_row(
            mean_case(rademacher, 8)), gaussian_fit),
        "difference_from_dop853": compare(reference, gaussian_fit)}
    output["case_fits"] = fits
    smoke_path = os.path.join(RESULTS, "smoke_ode_closure_smoke.json")
    if os.path.exists(smoke_path):
        with open(smoke_path) as handle:
            smoke = json.load(handle)
        strict = next(row for row in smoke["rows"] if row["case_id"] == "dop853_probe0_tol1e-06")
        comparisons = []
        for row in smoke["rows"]:
            for u, actual, reference_lambda in zip(
                    strict["families"]["W2"],
                    row["families"]["W2"],
                    strict["families"]["W2"]):
                comparisons.append({"case_id": row["case_id"], "u": u["u_rfft"],
                                    "lambda": actual["lambda"],
                                    "lambda_minus_strict": actual["lambda"][0] - reference_lambda["lambda"][0]})
        output["strict_smoke_three_points"] = {"scope": "one image, W2, three operators",
                                               "comparisons": comparisons}
    output["source_sha256"] = {
        "ode_closure.json": hashlib.sha256(open(os.path.join(RESULTS, "ode_closure.json"),
                                                "rb").read()).hexdigest()}
    path = os.path.join(RESULTS, "ode_closure_analysis.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    for case, comparison in output["solver_comparisons"].items():
        print("[solver]", case, comparison["three_family_theta_difference"],
              {family: values["max_abs_lambda_difference_nats"]
               for family, values in comparison.items() if family != "three_family_theta_difference"})
    for count, entry in output["probe_prefixes"].items():
        print("[K]", count, entry["mean_fit_theta"])
    print("[Gaussian]", output["gaussian_comparison"]["difference_from_dop853"])
    print("[saved]", path)


if __name__ == "__main__":
    main()
