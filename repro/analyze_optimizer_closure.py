r"""Offline judge for optimizer_closure; no new model evaluations.

Use O0--O5 in sweep_optimizer_closure.py. Require 16 complete Adam profiles and eight complete
selected-point L-BFGS profiles. Summarise actual objective/gradient/start variability and the
association between clean Lambda and kernel bias. Whole-image cluster bootstrap (2000, seed
20261117) preserves both noise settings per source/image. This is a small setting-specific
association, not a causal or global-MAP result. L-BFGS uses a separate selected-point budget.
"""

import hashlib
import json
import math
import os

import numpy as np
from scipy.stats import spearmanr

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n": int(values.size), "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)), "min": float(values.min()),
            "max": float(values.max())}


def bootstrap(rows, seed=20261117, count=2000):
    rng = np.random.default_rng(seed)
    groups = sorted({(row["source"], row["img"]) for row in rows})
    correlations, factors, biases = [], [], []
    for _ in range(count):
        selected = [groups[index] for index in rng.integers(0, len(groups), size=len(groups))]
        sample = [row for group in selected for row in rows
                  if (row["source"], row["img"]) == group]
        factors.append(np.mean([row["argmin_theta"] / 1.5 for row in sample]))
        biases.append(np.mean([row["argmin_theta"] / 1.5 - 1.0 for row in sample]))
        x = np.asarray([row["clean_lambda"] for row in sample])
        y = np.asarray([row["argmin_theta"] / 1.5 - 1.0 for row in sample])
        correlations.append(float(spearmanr(x, y).statistic) if np.std(x) > 0 and np.std(y) > 0
                            else np.nan)
    return {"replicates": count, "seed": seed, "unit": "source/image cluster",
            "factor_ci95": np.nanpercentile(factors, [2.5, 97.5]).tolist(),
            "bias_ci95": np.nanpercentile(biases, [2.5, 97.5]).tolist(),
            "spearman_ci95": np.nanpercentile(correlations, [2.5, 97.5]).tolist()
                             if np.isfinite(correlations).any() else None,
            "valid_spearman": int(np.isfinite(correlations).sum())}


def main():
    with open(os.path.join(PROJ, "results", "optimizer_adam.json")) as handle:
        adam = json.load(handle)
    with open(os.path.join(PROJ, "results", "optimizer_lbfgs.json")) as handle:
        lbfgs = json.load(handle)
    if not adam.get("complete") or not lbfgs.get("complete"):
        raise RuntimeError("Optimizer sweeps are incomplete")
    if len(adam["records"]) != 16 or len(lbfgs["records"]) != 8:
        raise RuntimeError("Expected 16 Adam and 8 selected-point L-BFGS profiles")
    records = adam["records"]
    selected = [row for record in records for row in record["profile"]]
    runs = [row for record in records for row in record["runs"]]
    for record in records:
        if len(record["runs"]) != 63 or len(record["profile"]) != 21:
            raise RuntimeError("Incomplete Adam profile")
        if not np.isfinite(record["clean_lambda"]) or not all(
                np.isfinite([row["L"], row["gradient_rms_final"]]).all()
                for row in record["runs"]):
            raise RuntimeError("Non-finite optimizer measurement")
    spread = []
    for record in records:
        for theta in [round(0.125 * i, 4) for i in range(21)]:
            values = [row["L"] for row in record["runs"] if row["theta"] == theta]
            spread.append(max(values) - min(values))
    output = {"cfg": {"criteria": __doc__, "source": ["optimizer_adam.json", "optimizer_lbfgs.json"],
                      "script_sha256": sha256(__file__)},
              "direction": {}, "optimisation": {}, "clean_lambda_association": {},
              "lbfgs_selected_point_comparison": {}}
    for source in ("generated", "real", "all"):
        subset = records if source == "all" else [row for row in records if row["source"] == source]
        factors = [row["argmin_theta"] / 1.5 for row in subset]
        output["direction"][source] = {
            "n_profiles": len(subset),
            "over": sum(value > 1 for value in factors),
            "equal": sum(value == 1 for value in factors),
            "under": sum(value < 1 for value in factors),
            "factor": summary(factors),
            "bias": summary([value - 1.0 for value in factors]),
            "bootstrap": bootstrap(subset)}
    output["optimisation"] = {
        "runs": len(runs), "descent_fraction": float(np.mean([row["L_final_minus_initial"] < 0
                                                               for row in runs])),
        "selected_gradient_rms": summary([row["gradient_rms_final"] for row in selected]),
        "all_gradient_rms": summary([row["gradient_rms_final"] for row in runs]),
        "selected_last50_drift": summary([row["image_drift_rms_last50"] for row in selected]),
        "selected_max_abs_pixel": summary([row["max_abs_pixel"] for row in selected]),
        "within_theta_start_spread_L": summary(spread),
        "directional_score_ode_discrepancy": [row["directional_gradient_check"] for row in records],
        "note": "No global optimality or exact profile-MAP claim"}
    lambdas = np.asarray([row["clean_lambda"] for row in records])
    biases = np.asarray([row["argmin_theta"] / 1.5 - 1.0 for row in records])
    output["clean_lambda_association"] = {
        "spearman": float(spearmanr(lambdas, biases).statistic)
                    if np.std(lambdas) > 0 and np.std(biases) > 0 else None,
        "clean_lambda": summary(lambdas), "bootstrap": bootstrap(records),
        "note": "Zero kernel-bias variance makes correlation unidentified; no causal attribution"}
    comparison = []
    for record in lbfgs["records"]:
        key = (record["source"], record["img"], record["noise"])
        baseline = next(row for row in records
                        if (row["source"], row["img"], row["noise"]) == key)
        for row in record["runs"]:
            other = next(candidate for candidate in baseline["runs"]
                         if candidate["theta"] == row["theta"] and candidate["start"] == row["start"])
            comparison.append({"source": record["source"], "img": record["img"],
                               "theta": row["theta"], "start": row["start"],
                               "lbfgs_minus_adam_L": row["L"] - other["L"],
                               "lbfgs_gradient_rms": row["gradient_rms_final"],
                               "adam_gradient_rms": other["gradient_rms_final"],
                               "lbfgs_n_eval": row["n_eval"], "lbfgs_history": row["history"]})
    if len(comparison) != 48:
        raise RuntimeError("Expected 48 matched selected-point runs")
    output["lbfgs_selected_point_comparison"] = {
        "runs": comparison,
        "lbfgs_minus_adam_L": summary([row["lbfgs_minus_adam_L"] for row in comparison]),
        "lbfgs_gradient_rms": summary([row["lbfgs_gradient_rms"] for row in comparison]),
        "adam_gradient_rms": summary([row["adam_gradient_rms"] for row in comparison]),
        "note": "Matched theta/start/probe, different optimiser budgets and selected grid only"}
    output["source_sha256"] = {name: sha256(os.path.join(PROJ, "results", name))
                               for name in ("optimizer_adam.json", "optimizer_lbfgs.json")}
    for name in ("optimizer_adam_x.pt", "optimizer_lbfgs_x.pt"):
        path = os.path.join(PROJ, "results", name)
        if not os.path.exists(path):
            raise RuntimeError("Missing selected endpoint tensors: " + name)
        output["source_sha256"][name] = sha256(path)
    path = os.path.join(PROJ, "results", "optimizer_closure_analysis.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[direction]", output["direction"])
    print("[optimisation]", output["optimisation"])
    print("[association]", output["clean_lambda_association"])
    print("[saved]", path)


if __name__ == "__main__":
    main()
