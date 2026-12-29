r"""Offline judge for the independent NCSN++ CIFAR experiment; no new measurements.

Use S0--S5 in sweep_score_sde_cifar.py. Require 900 unique complete rows from 100 real test
images. Use exact Clopper--Pearson sign intervals and 10000 whole-image cluster bootstraps
(seed 20261117), never treating the 900 triples as independent. Sigma trajectories and solver
point checks are descriptive, not universal scaling or controlled-resolution conclusions.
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
    array = np.asarray(values, dtype=np.float64)
    return {"n": int(array.size), "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)), "min": float(array.min()), "max": float(array.max())}


def cluster_mean(values, rng):
    values = np.asarray(values)
    samples = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return np.percentile(samples, [2.5, 97.5]).tolist()


def main():
    with open(os.path.join(PROJ, "results", "score_sde_cifar100.json")) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or raw["cfg"]["smoke"] or raw["cfg"]["solver_check"]:
        raise RuntimeError("Need complete non-smoke full model results")
    rows = raw["rows"]
    if len(rows) != 900 or len({(r["img"], r["sigma"], r["family"], r["theta"]) for r in rows}) != 900:
        raise RuntimeError("Expected 900 unique complete rows")
    if not all(np.isfinite([r["q_sharp"], r["q_blur"], r["lambda"]]) for r in rows):
        raise RuntimeError("Non-finite model measurement")
    rng = np.random.default_rng(20261117)
    output = {"cfg": {"criteria": __doc__, "source": "score_sde_cifar100.json",
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "by_sigma": {}, "by_kernel": {}, "trajectories": []}
    for sigma in sorted({row["sigma"] for row in rows}):
        subset = [row for row in rows if row["sigma"] == sigma]
        image_means = [np.mean([row["lambda"] for row in subset if row["img"] == index])
                       for index in range(100)]
        output["by_sigma"][str(sigma)] = {
            "raw_positive": sum(row["lambda"] > 0 for row in subset), "raw_pairs": len(subset),
            "all_three_kernels_positive": {
                "count": sum(all(row["lambda"] > 0 for row in subset if row["img"] == index)
                             for index in range(100)),
                "clopper_pearson95": cp(sum(all(row["lambda"] > 0 for row in subset if row["img"] == index)
                                            for index in range(100)), 100)},
            "image_mean": summary(image_means), "cluster_mean95": cluster_mean(image_means, rng)}
    for family, theta in sorted({(row["family"], row["theta"]) for row in rows}):
        subset = [row for row in rows if row["family"] == family and row["theta"] == theta]
        entry = {"raw_positive": sum(row["lambda"] > 0 for row in subset), "raw_pairs": len(subset)}
        for sigma in sorted({row["sigma"] for row in subset}):
            selected = [row for row in subset if row["sigma"] == sigma]
            positive = sum(row["lambda"] > 0 for row in selected)
            entry[str(sigma)] = {"positive": positive, "clopper_pearson95": cp(positive, 100),
                                 "mean": summary([row["lambda"] for row in selected]),
                                 "cluster_mean95": cluster_mean([row["lambda"] for row in selected], rng)}
        output["by_kernel"][family] = entry
    for index in range(100):
        record = {"img": index, "raw_test_index": next(row["raw_test_index"] for row in rows
                                                        if row["img"] == index), "kernels": {}}
        for family, theta in sorted({(row["family"], row["theta"]) for row in rows}):
            selected = sorted([row for row in rows if row["img"] == index
                               and row["family"] == family and row["theta"] == theta],
                              key=lambda row: row["sigma"])
            record["kernels"][family] = {
                "sigma": [row["sigma"] for row in selected],
                "lambda": [row["lambda"] for row in selected],
                "all_sigma_positive": all(row["lambda"] > 0 for row in selected),
                "sign_reversal_001_to_02": selected[0]["lambda"] * selected[-1]["lambda"] < 0}
        record["all_kernels_all_sigma_positive"] = all(
            item["all_sigma_positive"] for item in record["kernels"].values())
        output["trajectories"].append(record)
    output["all_kernels_all_sigma_positive"] = {
        "count": sum(row["all_kernels_all_sigma_positive"] for row in output["trajectories"]),
        "clopper_pearson95": cp(sum(row["all_kernels_all_sigma_positive"]
                                    for row in output["trajectories"]), 100)}
    output["sign_reversal_counts"] = {family: sum(row["kernels"][family]["sign_reversal_001_to_02"]
        for row in output["trajectories"]) for family in output["by_kernel"]}
    solver_path = os.path.join(PROJ, "results", "score_sde_solver_check.json")
    if os.path.exists(solver_path):
        with open(solver_path) as handle:
            checks = json.load(handle)
        output["solver_checks"] = checks
        comparisons = []
        for check in checks["solver_checks"]:
            baseline = next(row for row in rows if row["img"] == 0 and row["sigma"] == check["sigma"]
                            and row["family"] == "gaussian" and row["theta"] == 1.0)
            comparisons.append({**check, "lambda_minus_default": check["lambda"] - baseline["lambda"]})
        output["solver_comparison"] = comparisons
    output["source_sha256"] = {name: hashlib.sha256(open(os.path.join(PROJ, "results", name),
        "rb").read()).hexdigest() for name in ("score_sde_cifar100.json", "score_sde_cifar100_probes.pt")}
    path = os.path.join(PROJ, "results", "score_sde_cifar100_analysis.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[sigma]", output["by_sigma"])
    print("[kernels]", output["by_kernel"])
    print("[all positive]", output["all_kernels_all_sigma_positive"])
    print("[reversals]", output["sign_reversal_counts"])
    print("[saved]", path)


if __name__ == "__main__":
    main()
