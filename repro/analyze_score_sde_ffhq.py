r"""Offline judge for the native real-FFHQ continuous-VE experiment; no new measurements.

Use F0--F4 in sweep_score_sde_ffhq.py. Require 900 unique rows from 100 real FFHQ images.
Report exact image-level sign intervals, 10000 whole-image cluster mean bootstraps (seed
20261117), and Lambda/N for N=3*256*256. These are training-distribution real-image pilots,
not held-out, controlled-resolution, or universal cross-model conclusions.
"""

import hashlib
import json
import os

import numpy as np
from scipy.stats import beta as beta_distribution

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cp(successes, total):
    low = 0.0 if successes == 0 else float(beta_distribution.ppf(.025, successes, total-successes+1))
    high = 1.0 if successes == total else float(beta_distribution.ppf(.975, successes+1, total-successes))
    return [low, high]


def summary(values):
    array = np.asarray(values)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1)),
            "min": float(array.min()), "max": float(array.max()),
            "mean_per_scalar": float(array.mean() / (3 * 256 * 256))}


def cluster(values, rng):
    values = np.asarray(values)
    samples = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return np.percentile(samples, [2.5, 97.5]).tolist()


def main():
    with open(os.path.join(PROJ, "results", "score_sde_ffhq100.json")) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or raw["cfg"]["smoke"] or raw["cfg"]["solver_check"]:
        raise RuntimeError("Need complete native-FFHQ results")
    rows = raw["rows"]
    if len(rows) != 900 or len({(r["img"], r["sigma"], r["family"], r["theta"]) for r in rows}) != 900:
        raise RuntimeError("Expected 900 unique complete rows")
    if not all(np.isfinite([r["q_sharp"], r["q_blur"], r["lambda"]]).all() for r in rows):
        raise RuntimeError("Non-finite FFHQ measurement")
    rng = np.random.default_rng(20261117)
    output = {"cfg": {"criteria": __doc__, "source": "score_sde_ffhq100.json",
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "by_sigma": {}, "by_kernel": {}, "sign_reversal_counts": {}}
    for sigma in sorted({row["sigma"] for row in rows}):
        subset = [row for row in rows if row["sigma"] == sigma]
        image_means = [np.mean([row["lambda"] for row in subset if row["img"] == index])
                       for index in range(100)]
        unanimous = sum(all(row["lambda"] > 0 for row in subset if row["img"] == index)
                        for index in range(100))
        output["by_sigma"][str(sigma)] = {
            "raw_positive": sum(row["lambda"] > 0 for row in subset), "raw_pairs": len(subset),
            "all_three_kernels_positive": {"count": unanimous, "clopper_pearson95": cp(unanimous, 100)},
            "image_mean": summary(image_means), "cluster_mean95": cluster(image_means, rng)}
    for family, theta in sorted({(row["family"], row["theta"]) for row in rows}):
        subset = [row for row in rows if row["family"] == family and row["theta"] == theta]
        entry = {}
        for sigma in sorted({row["sigma"] for row in subset}):
            selected = [row for row in subset if row["sigma"] == sigma]
            positive = sum(row["lambda"] > 0 for row in selected)
            entry[str(sigma)] = {"positive": positive, "clopper_pearson95": cp(positive, 100),
                                 "mean": summary([row["lambda"] for row in selected]),
                                 "cluster_mean95": cluster([row["lambda"] for row in selected], rng)}
        output["by_kernel"][family] = entry
        reversals = 0
        for index in range(100):
            selected = sorted([row for row in subset if row["img"] == index], key=lambda row: row["sigma"])
            reversals += selected[0]["lambda"] * selected[-1]["lambda"] < 0
        output["sign_reversal_counts"][family] = reversals
    unanimous = 0
    for index in range(100):
        selected = [row for row in rows if row["img"] == index]
        unanimous += all(row["lambda"] > 0 for row in selected)
    output["all_kernels_all_sigma_positive"] = {"count": unanimous,
                                                "clopper_pearson95": cp(unanimous, 100)}
    solver_path = os.path.join(PROJ, "results", "score_sde_ffhq_solver.json")
    if os.path.exists(solver_path):
        with open(solver_path) as handle:
            checks = json.load(handle)
        comparisons = []
        for check in checks["solver_checks"]:
            baseline = next(row for row in rows if row["img"] == 0 and row["sigma"] == check["sigma"]
                            and row["family"] == "gaussian" and row["theta"] == 1.0)
            comparisons.append({**check, "lambda_minus_default": check["lambda"] - baseline["lambda"]})
        output["solver_comparison"] = comparisons
    output["source_sha256"] = {name: hashlib.sha256(open(os.path.join(PROJ, "results", name),
        "rb").read()).hexdigest() for name in ("score_sde_ffhq100.json", "score_sde_ffhq100_probes.pt",
                                            "ffhq256_real_manifest.json", "score_sde_ffhq_asset.json")}
    path = os.path.join(PROJ, "results", "score_sde_ffhq100_analysis.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[sigma]", output["by_sigma"])
    print("[kernels]", output["by_kernel"])
    print("[all positive]", output["all_kernels_all_sigma_positive"])
    print("[reversals]", output["sign_reversal_counts"])
    print("[saved]", path)


if __name__ == "__main__":
    main()
