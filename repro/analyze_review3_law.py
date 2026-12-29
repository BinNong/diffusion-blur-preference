r"""Review-3 scaling-law analysis, using stored measurements only (no GPU).

Criteria and protocols fixed on 2026-11-17 after reading review3 and before execution.
R0: reproduce the frozen review2 derivative estimates to 1e-6 before interpreting any new fit.
R1: directly fit the integrated curve to arithmetic-mean Lambda, without a polynomial derivative.
    The primary equal-operator-weight objective is residual log(predicted Lambda)-log(mean Lambda)
    on 0.13<=u<=0.86. The shared b_inf,A,q and one intercept per shape are estimated jointly;
    the intercept is relative to u_ref=0.4. A secondary unweighted-nats fit is diagnostic only.
    Compare b(u)=b_inf (power), b_inf+A*u (linear), b_inf+A*u^q (one-power), and
    b_inf+A*u^q+B*u^(2q) (two-power). AIC/BIC use the log residuals and count all intercepts
    and one residual variance; they are descriptive because operators are not independent.
R2: hold out each dense shape in turn; fit the other two, calibrate only its log-log interpolated
    Lambda(u_ref), and predict all other stored points. For seven physical smooth references,
    leave one out and calibrate at its measured Lambda(0.4). Fit all seven to predict each of
    W1/W4/B1/M2 at its four non-anchor points in the declared domain. W2 is a construction
    control, and ideal low-pass is a separate boundary case, not counted as a smooth success.
    Report per-shape and pooled nats MAE/RMSE, relative RMSE, median absolute relative error,
    and log RMSE. No post-hoc tolerance or claim of zero-measurement prediction is allowed.
R3: compare the direct fit with the original polynomial derivative and a shape-preserving cubic
    spline derivative. Report their b-curve discrepancies, not only extrapolated parameters.
    Refit the direct estimator on the three previously declared windows.
R4: 2000 shared-index image bootstraps (seed 20261117) for the direct primary estimator. Save
    parameter draws and covariance/correlation; the chi-square(3) 95% ellipsoid is a joint
    large-sample approximation, not an exact confidence region. Propagate the four existing
    probes and same-probe RK45 tolerance pair through the direct estimator, without claiming
    a total uncertainty interval or adding new ODE evaluations.
R5: model-form ranking is based on held-out predictions, with information criteria secondary.
    A better fit does not prove a physical mechanism or functional-form uniqueness.

Run: ./venv2/bin/python repro/analyze_review3_law.py --nboot 2000
"""

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.stats import chi2

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review2 import DENSE, PARAMETERS, fit_once, load_dense

U_REF = 0.4
DOMAIN = (0.13, 0.86)
SMOOTH = [("gaussian", 1.0), ("gaussian", 2.0), ("defocus", 1.0),
          ("defocus", 2.0), ("airy", 4.0), ("motion", 3.0), ("motion", 7.0)]
EXTERNAL = ["W1", "W4", "B1", "M2"]
MODEL_SPECS = {
    "power_law": (["b_inf"], [(-100.0, 100.0)], [[-1.0]]),
    "linear_b": (["b_inf", "A"], [(-100.0, 100.0), (-100.0, 100.0)],
                 [[-0.73, -1.5]]),
    "one_power": (["b_inf", "A", "q"],
                  [(-100.0, 100.0), (-100.0, 100.0), (0.1, 12.0)],
                  [[-0.73, -7.2, 3.4], [-0.5, -3.0, 2.0],
                   [-1.0, -10.0, 5.0], [-0.4, -4.0, 8.0]]),
    "two_power": (["b_inf", "A", "q", "B"],
                  [(-100.0, 100.0), (-100.0, 100.0), (0.1, 12.0), (-100.0, 100.0)],
                  [[-0.73, -7.2, 3.4, 0.0], [-0.7, -5.0, 2.0, -0.1],
                   [-1.0, -8.0, 3.0, 0.1], [-0.5, -5.0, 5.0, -0.1]]),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def name_of(key):
    return key if isinstance(key, str) else "%s/%g" % key


def exponent(u, theta, model):
    values = dict(zip(MODEL_SPECS[model][0], theta))
    u = np.asarray(u, dtype=np.float64)
    if model == "power_law":
        return np.full_like(u, values["b_inf"])
    if model == "linear_b":
        return values["b_inf"] + values["A"] * u
    result = values["b_inf"] + values["A"] * u ** values["q"]
    if model == "two_power":
        result = result + values["B"] * u ** (2.0 * values["q"])
    return result


def integrated_base(u, theta, model):
    values = dict(zip(MODEL_SPECS[model][0], theta))
    u = np.asarray(u, dtype=np.float64)
    answer = values["b_inf"] * np.log(u / U_REF)
    if model == "power_law":
        return answer
    if model == "linear_b":
        return answer + values["A"] * (u - U_REF)
    q = values["q"]
    answer = answer + values["A"] * (u ** q - U_REF ** q) / q
    if model == "two_power":
        answer = answer + values["B"] * (u ** (2.0 * q) - U_REF ** (2.0 * q)) / (2.0 * q)
    return answer


def matrices(curves):
    names = list(curves)
    us, values = [], []
    for name in names:
        u = np.asarray(curves[name][0], dtype=np.float64)
        selected = (u >= DOMAIN[0]) & (u <= DOMAIN[1])
        means = np.asarray(curves[name][1], dtype=np.float64).mean(axis=0)[selected]
        if not np.all((u > 0) & (u <= 1)) or not np.any(selected):
            raise RuntimeError("Invalid spectral coordinates or empty fit domain")
        if np.any(means <= 0) or not np.isfinite(means).all():
            raise RuntimeError("Positive finite mean Lambda is required on the fit grid")
        us.append(u[selected])
        values.append(means)
    return names, us, values


def fit_integrated(curves, model="one_power", response="log", starts=None):
    names, us, values = matrices(curves)
    n_shapes = len(names)
    shape_index = np.concatenate([np.full(len(u), index) for index, u in enumerate(us)])
    u_all = np.concatenate(us)
    observed = np.concatenate(values)
    y = np.log(observed)
    _, bounds, default_starts = MODEL_SPECS[model]
    lower = np.asarray([bound[0] for bound in bounds])
    upper = np.asarray([bound[1] for bound in bounds])
    starts = default_starts if starts is None else starts

    def unpack(theta):
        base = np.concatenate([integrated_base(u, theta, model) for u in us])
        intercepts = np.asarray([np.mean(y[shape_index == index] - base[shape_index == index])
                                 for index in range(n_shapes)])
        return base, intercepts

    def residual(theta):
        base, intercepts = unpack(theta)
        return base + intercepts[shape_index] - y

    candidates = []
    for start in starts:
        start = np.clip(np.asarray(start, dtype=np.float64), lower + 1e-9, upper - 1e-9)
        result = least_squares(residual, start, bounds=(lower, upper),
                               max_nfev=4000, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        if np.isfinite(result.cost):
            candidates.append(result)
    if not candidates:
        raise RuntimeError("No finite integrated fit for " + model)
    best = min(candidates, key=lambda result: result.cost)
    theta = best.x
    base, intercepts = unpack(theta)
    log_prediction = base + intercepts[shape_index]
    errors = log_prediction - y
    n = y.size
    k = len(theta) + n_shapes + 1
    sse = float(np.sum(errors ** 2))
    aic = n * math.log(sse / n) + 2.0 * k
    bic = n * math.log(sse / n) + math.log(n) * k
    aicc = aic + (2.0 * k * (k + 1) / (n - k - 1) if n > k + 1 else float("inf"))
    common_u = us[0] if all(np.array_equal(us[0], u) for u in us[1:]) else None
    output = {"model": model, "response": response, "shapes": [name_of(name) for name in names],
              "parameters": dict(zip(MODEL_SPECS[model][0], map(float, theta))),
              "theta": theta.tolist(), "intercepts_relative_to_u_ref": dict(
                  zip([name_of(name) for name in names], intercepts.tolist())),
              "n": n, "k_including_variance": k, "log_rmse": math.sqrt(sse / n),
              "nats_rmse": float(np.sqrt(np.mean((np.exp(log_prediction) - observed) ** 2))),
              "aic": aic, "aicc": aicc, "bic": bic,
              "u": None if common_u is None else common_u.tolist(),
              "u_by_shape": [u.tolist() for u in us], "shape_index": shape_index.tolist(),
              "observed_log_lambda": y.tolist(), "predicted_log_lambda": log_prediction.tolist(),
              "optimizer_success": bool(best.success), "optimizer_cost": float(best.cost)}
    if response == "nats":
        full_lower = np.concatenate((lower, np.full(n_shapes, -20.0)))
        full_upper = np.concatenate((upper, np.full(n_shapes, 20.0)))

        def nats_residual(full_theta):
            shared = full_theta[:len(theta)]
            offsets = full_theta[len(theta):]
            prediction = np.concatenate([integrated_base(u, shared, model) for u in us])
            prediction = prediction + offsets[shape_index]
            if np.max(prediction) > 700:
                raise FloatingPointError("Unbounded nats prediction")
            return (np.exp(prediction) - observed) / 1000.0

        nats_candidates = []
        for start in starts:
            shared = np.clip(np.asarray(start), lower + 1e-9, upper - 1e-9)
            base = np.concatenate([integrated_base(u, shared, model) for u in us])
            offsets = np.asarray([np.mean(y[shape_index == index] - base[shape_index == index])
                                  for index in range(n_shapes)])
            initial = np.concatenate((shared, offsets))
            result = least_squares(nats_residual, initial, bounds=(full_lower, full_upper),
                                   max_nfev=4000, ftol=1e-11, xtol=1e-11, gtol=1e-11)
            if np.isfinite(result.cost):
                nats_candidates.append(result)
        if not nats_candidates:
            raise RuntimeError("No finite nats fit")
        best_nats = min(nats_candidates, key=lambda result: result.cost)
        shared = best_nats.x[:len(theta)]
        output["parameters"] = dict(zip(MODEL_SPECS[model][0], map(float, shared)))
        output["theta"] = shared.tolist()
        output["secondary_nats_rmse"] = float(best_nats.cost * 2.0 / n) ** 0.5 * 1000.0
    return output


def dense_curves(dense, indices=None):
    result = {}
    for family in DENSE:
        u, values = dense[family]
        if np.max(np.abs(u - np.round(u, 4))) > 1e-10:
            raise RuntimeError("Dense common-u targets differ from their declared coordinates")
        result[family] = (np.round(u, 4), values if indices is None else values[indices])
    return result


def physical_curves():
    profiles = {}
    for filename in ("sweep_pshape_n120_A.json", "sweep_pshape_n120_BCV.json"):
        with open(os.path.join(RESULTS, filename)) as handle:
            raw = json.load(handle)
        if raw["cfg"]["nimg"] != 120 or raw["cfg"]["t"] != 0.002:
            raise RuntimeError("Wrong physical reference configuration")
        for row in raw["rows"]:
            meta = row["meta"]
            if "family" not in meta:
                continue
            key = (meta["family"], float(meta["theta"]))
            profiles.setdefault(key, {})[round(1.0 - float(row["kunif"]), 12)] = row
    result = {}
    for key, entries in profiles.items():
        ordered = sorted(entries.items(), reverse=True)
        result[key] = (np.asarray([item[0] for item in ordered]),
                       np.stack([np.asarray(item[1]["lam_per_img"], dtype=np.float64)
                                 for item in ordered], axis=1))
    return result


def new_curves():
    with open(os.path.join(RESULTS, "sweep_law_n120.json")) as handle:
        raw = json.load(handle)
    if raw["cfg"]["nimg"] != 120 or raw["cfg"]["t"] != 0.002:
        raise RuntimeError("Wrong new-shape configuration")
    profiles = {}
    for row in raw["rows"]:
        profiles.setdefault(row["meta"]["fid"], []).append(row)
    result = {}
    for key, rows in profiles.items():
        rows.sort(key=lambda row: -float(row["kunif"]))
        result[key] = (np.asarray([1.0 - float(row["kunif"]) for row in rows]),
                       np.stack([np.asarray(row["lam_per_img"], dtype=np.float64)
                                 for row in rows], axis=1))
    return result


def log_interpolate(u, values, target=U_REF):
    u = np.asarray(u)
    values = np.asarray(values)
    exact = np.isclose(u, target, rtol=0.0, atol=1e-10)
    if exact.any():
        return float(np.log(values[exact][0]))
    order = np.argsort(u)
    return float(np.interp(math.log(target), np.log(u[order]), np.log(values[order])))


def error_summary(u, observed, predicted):
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error = predicted - observed
    relative = error / observed
    return {"n": int(observed.size), "u": np.asarray(u).tolist(),
            "observed": observed.tolist(), "predicted": predicted.tolist(),
            "mae_nats": float(np.mean(np.abs(error))),
            "rmse_nats": float(np.sqrt(np.mean(error ** 2))),
            "relative_rmse": float(np.sqrt(np.mean(relative ** 2))),
            "median_absolute_relative_error": float(np.median(np.abs(relative))),
            "log_rmse": float(np.sqrt(np.mean(np.log(predicted / observed) ** 2))),
            "max_absolute_relative_error": float(np.max(np.abs(relative)))}


def pooled_error(rows):
    return error_summary(np.concatenate([np.asarray(row["u"]) for row in rows]),
                         np.concatenate([np.asarray(row["observed"]) for row in rows]),
                         np.concatenate([np.asarray(row["predicted"]) for row in rows]))


def predict_held_out(train, test, model):
    fit = fit_integrated(train, model)
    u, values = test
    means = values.mean(axis=0)
    anchor = log_interpolate(u, means)
    predicted = np.exp(anchor + integrated_base(u, fit["theta"], model))
    selected = (u >= DOMAIN[0]) & (u <= DOMAIN[1]) & ~np.isclose(u, U_REF, atol=1e-10)
    return error_summary(u[selected], means[selected], predicted[selected])


def generalisation(dense, physical, new):
    output = {}
    for model in MODEL_SPECS:
        entry = {"dense_leave_one_out": {}, "reference_leave_one_out": {},
                 "reference_fit": fit_integrated({key: physical[key] for key in SMOOTH}, model)}
        for held in DENSE:
            train = {key: dense[key] for key in DENSE if key != held}
            entry["dense_leave_one_out"][held] = predict_held_out(train, dense[held], model)
        for held in SMOOTH:
            train = {key: physical[key] for key in SMOOTH if key != held}
            entry["reference_leave_one_out"][name_of(held)] = predict_held_out(
                train, physical[held], model)
        train = {key: physical[key] for key in SMOOTH}
        for key in EXTERNAL + ["W2", ("lowpass", 0.25)]:
            source = new[key] if isinstance(key, str) else physical[key]
            entry.setdefault("external", {})[name_of(key)] = predict_held_out(train, source, model)
        entry["pooled"] = {
            "dense_leave_one_out": pooled_error(list(entry["dense_leave_one_out"].values())),
            "reference_leave_one_out": pooled_error(list(entry["reference_leave_one_out"].values())),
            "four_external_shapes": pooled_error([entry["external"][key] for key in EXTERNAL]),
            "hard_cut_boundary": entry["external"][name_of(("lowpass", 0.25))],
        }
        output[model] = entry
    return output


def b_curve(fit, u):
    return exponent(u, fit["theta"], fit["model"])


def estimator_comparison(dense):
    fits = {family: fit_once(dense, family) for family in DENSE}
    expected = {"W2": (-0.7115386522279126, -7.360020959843477, 3.325755269948318),
                "W8": (-0.7429181064822714, -7.203132105124114, 3.4894541596213706),
                "TK50": (-0.7348145719171694, -7.111165631824027, 3.4497714135609105)}
    for family, target in expected.items():
        for key, value in zip(PARAMETERS, target):
            if fits[family] is None or abs(fits[family][key] - value) > 1e-6:
                raise RuntimeError("R0 frozen derivative fit failed")
    direct = fit_integrated(dense_curves(dense))
    u = np.asarray(direct["u"])
    polynomial, spline = [], []
    for family in DENSE:
        full_u, values = dense[family]
        means = values.mean(axis=0)
        coefficients = np.polyfit(np.log(full_u), np.log(means), 5)
        polynomial.append(np.polyval(np.polyder(coefficients), np.log(u)))
        curve = PchipInterpolator(np.log(full_u[::-1]), np.log(means[::-1]))
        spline.append(curve.derivative()(np.log(u)))
    direct_values = b_curve(direct, u)
    polynomial = np.asarray(polynomial)
    spline = np.asarray(spline)
    return {"r0_reproduced": True, "original_per_family_fits": fits,
            "max_abs_direct_minus_polynomial_b": float(np.max(np.abs(direct_values[None, :] - polynomial))),
            "rms_direct_minus_polynomial_b": float(np.sqrt(np.mean((direct_values[None, :] - polynomial) ** 2))),
            "max_abs_direct_minus_spline_b": float(np.max(np.abs(direct_values[None, :] - spline))),
            "rms_direct_minus_spline_b": float(np.sqrt(np.mean((direct_values[None, :] - spline) ** 2))),
            "u": u.tolist(), "polynomial_b": polynomial.tolist(), "spline_b": spline.tolist(),
            "direct_b": direct_values.tolist()}


def bootstrap(dense, count, seed):
    rng = np.random.default_rng(seed)
    initial = fit_integrated(dense_curves(dense))["theta"]
    starts = [initial, [-0.73, -7.2, 3.4], [-0.5, -3.0, 2.0]]
    draws = []
    for _ in range(count):
        indices = rng.integers(0, 120, size=120)
        fit = fit_integrated(dense_curves(dense, indices), starts=starts)
        draws.append(fit["theta"])
    draws = np.asarray(draws)
    covariance = np.cov(draws, rowvar=False, ddof=1)
    correlation = np.corrcoef(draws, rowvar=False)
    return {"requested": count, "seed": seed, "completed": len(draws),
            "mean": draws.mean(axis=0).tolist(), "sd": draws.std(axis=0, ddof=1).tolist(),
            "percentile95": np.percentile(draws, [2.5, 97.5], axis=0).T.tolist(),
            "covariance": covariance.tolist(), "correlation": correlation.tolist(),
            "joint_normal_approximation": {"degrees_of_freedom": 3,
                "chi_square_95": float(chi2.ppf(0.95, 3)),
                "note": "ellipsoid centred at point estimate with this covariance"},
            "draws": draws.tolist()}


def stability_direct():
    with open(os.path.join(RESULTS, "law_stability.json")) as handle:
        raw = json.load(handle)
    rows = {}
    for row in raw["rows"]:
        if len(row["operators"]) != 20:
            raise RuntimeError("Incomplete stability curve")
        u = np.asarray([item["u_rfft"] for item in row["operators"]])
        values = np.asarray([item["lambda"] for item in row["operators"]]).T
        key = (row["family"], row["replicate"], row["rtol"])
        rows[key] = fit_integrated({row["family"]: (u, values)})["theta"]
    result = {}
    for family in DENSE:
        values = np.asarray([rows[(family, repeat, 1e-5)] for repeat in range(4)])
        default = np.asarray(rows[(family, 0, 1e-5)])
        strict = np.asarray(rows[(family, 0, 1e-6)])
        result[family] = {"probe_mean": values.mean(axis=0).tolist(),
                          "probe_sd": values.std(axis=0, ddof=1).tolist(),
                          "default_minus_strict_tolerance": (default - strict).tolist()}
    means = np.asarray([np.mean([rows[(family, repeat, 1e-5)] for family in DENSE], axis=0)
                        for repeat in range(4)])
    result["three_family_mean_probe_sd"] = means.std(axis=0, ddof=1).tolist()
    result["scope"] = "Four images, four probes, three shapes, t=0.002; no total interval"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nboot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--out", default="review3_scaling_law.json")
    args = parser.parse_args()
    if args.nboot < 100:
        raise ValueError("R4 requires at least 100 bootstrap replicates")
    dense = load_dense()
    comparison = estimator_comparison(dense)
    fits = {model: fit_integrated(dense_curves(dense), model) for model in MODEL_SPECS}
    nats_fit = fit_integrated(dense_curves(dense), response="nats")
    sensitivity = []
    global DOMAIN
    original_domain = DOMAIN
    for window in ((0.13, 0.86), (0.14, 0.74), (0.18, 0.65)):
        DOMAIN = window
        fit = fit_integrated(dense_curves(dense))
        sensitivity.append({"window": list(window), "parameters": fit["parameters"],
                            "log_rmse": fit["log_rmse"],
                            "b_at": {str(u): float(exponent(u, fit["theta"], "one_power"))
                                     for u in (0.15, 0.35, 0.65)}})
    DOMAIN = original_domain
    output = {"cfg": {"date": "2026-11-17", "analysis": "post-hoc review3; no new measurements",
                      "domain": list(DOMAIN), "u_ref": U_REF, "nboot": args.nboot,
                      "seed": args.seed, "criteria": __doc__,
                      "script_sha256": sha256(__file__)},
              "r0_estimator_comparison": comparison,
              "direct_candidate_fits": fits, "secondary_unweighted_nats_fit": nats_fit,
              "direct_window_sensitivity": sensitivity,
              "generalisation": generalisation(dense, physical_curves(), new_curves()),
              "image_bootstrap": bootstrap(dense, args.nboot, args.seed),
              "existing_probe_and_tolerance_propagation": stability_direct()}
    sources = ["sweep_bdense_n120.json", "sweep_blow_n120.json",
               "sweep_pshape_n120_A.json", "sweep_pshape_n120_BCV.json",
               "sweep_law_n120.json", "law_stability.json"]
    output["source_sha256"] = {name: sha256(os.path.join(RESULTS, name)) for name in sources}
    path = os.path.join(RESULTS, args.out)
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[R0]", json.dumps(comparison, indent=1))
    for model, fit in fits.items():
        pooled = output["generalisation"][model]["pooled"]
        print("[fit]", model, fit["parameters"], "logRMSE", fit["log_rmse"],
              "AIC/BIC", fit["aic"], fit["bic"])
        print("[prediction]", model,
              "dense", pooled["dense_leave_one_out"]["relative_rmse"],
              "reference", pooled["reference_leave_one_out"]["relative_rmse"],
              "external", pooled["four_external_shapes"]["relative_rmse"],
              "hard-cut", pooled["hard_cut_boundary"]["relative_rmse"])
    print("[bootstrap covariance]", output["image_bootstrap"]["covariance"])
    print("[probe/tolerance]", json.dumps(output["existing_probe_and_tolerance_propagation"], indent=1))
    print("[saved]", path)


if __name__ == "__main__":
    main()
