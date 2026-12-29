r"""Offline judge for the 100-image BSDS expansion; no GPU or new measurements.

The criteria are E0--E4 in repro/sweep_real_expanded.py, frozen before the expanded sweep.
E3's 0.05-nat reproduction threshold must be evaluated as written and not relaxed. Require a
complete 1200-row, non-smoke sweep with 100 distinct images and unique (image,kernel,t) rows.
Report image-level exact sign intervals and 10000 whole-image cluster bootstraps, seed 20261117.
First-32 and new-68 summaries and their independent-group mean differences are descriptive;
no positivity or universal-model threshold is used. Do not count pairs as independent.
"""

import hashlib
import json
import math
import os

import numpy as np
from scipy.stats import beta as beta_distribution

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cp_interval(successes, total):
    lower = 0.0 if successes == 0 else float(beta_distribution.ppf(
        0.025, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta_distribution.ppf(
        0.975, successes + 1, total - successes))
    return [lower, upper]


def summary(values):
    array = np.asarray(values, dtype=np.float64)
    return {"n_images": int(array.size), "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)), "se": float(array.std(ddof=1) / math.sqrt(array.size)),
            "min": float(array.min()), "max": float(array.max())}


def bootstrap_mean(values, rng, count=10000):
    values = np.asarray(values)
    indices = rng.integers(0, len(values), size=(count, len(values)))
    means = values[indices].mean(axis=1)
    return {"ci95": np.percentile(means, [2.5, 97.5]).tolist(),
            "seed": 20261117, "replicates": count, "unit": "whole image"}


def main():
    with open(os.path.join(RESULTS, "real_bsds100_edm.json")) as handle:
        new = json.load(handle)
    with open(os.path.join(RESULTS, "real_bsds_edm.json")) as handle:
        old = json.load(handle)
    if not new.get("complete") or new["cfg"]["nimg"] != 100 or new["cfg"]["smoke"]:
        raise RuntimeError("E4 requires the complete non-smoke 100-image sweep")
    if len(new["rows"]) != 1200 or len({row["img"] for row in new["rows"]}) != 100:
        raise RuntimeError("E4 expected 1200 rows from 100 images")
    keys = [(row["img"], row["t"], row["family"], row["theta"]) for row in new["rows"]]
    if len(set(keys)) != len(keys):
        raise RuntimeError("E4 duplicate rows")
    rng = np.random.default_rng(20261117)
    output = {"cfg": {"criteria": __doc__, "source": "real_bsds100_edm.json",
                      "old_source": "real_bsds_edm.json", "seed": 20261117,
                      "replicates": 10000, "script_sha256": sha256(__file__)}, "groups": {}}
    for t in (0.002, 0.2):
        rows_t = [row for row in new["rows"] if row["t"] == t]
        kernels = sorted({(row["family"], row["theta"]) for row in rows_t})
        group = {"kernels": [], "raw_pairs": len(rows_t),
                 "raw_positive_pairs": sum(row["lambda"] > 0 for row in rows_t)}
        for kernel in kernels:
            rows = [row for row in rows_t if (row["family"], row["theta"]) == kernel]
            if len(rows) != 100:
                raise RuntimeError("E4 incomplete kernel")
            positives = sum(row["lambda"] > 0 for row in rows)
            entry = {"family": kernel[0], "theta": kernel[1], "positive": positives,
                     "clopper_pearson95": cp_interval(positives, 100),
                     "all_100": summary([row["lambda"] for row in rows]), "subsets": {}}
            for label, subset in (("first_32", rows[:32]), ("new_68", rows[32:])):
                entry["subsets"][label] = summary([row["lambda"] for row in subset])
                entry["subsets"][label]["positive"] = sum(row["lambda"] > 0 for row in subset)
                entry["subsets"][label]["clopper_pearson95"] = cp_interval(
                    entry["subsets"][label]["positive"], len(subset))
            difference = rng.integers(0, 68, size=(10000, 68))
            difference = np.asarray([row["lambda"] for row in rows[32:]])[difference].mean(axis=1)
            difference -= np.asarray([row["lambda"] for row in rows[:32]])[
                rng.integers(0, 32, size=(10000, 32))].mean(axis=1)
            entry["new68_minus_first32"] = {
                "mean": entry["subsets"]["new_68"]["mean"] - entry["subsets"]["first_32"]["mean"],
                "ci95": np.percentile(difference, [2.5, 97.5]).tolist(),
                "note": "independent image-group bootstrap; no sign or superiority threshold"}
            group["kernels"].append(entry)
        per_image = []
        for index in range(100):
            selected = [row for row in rows_t if row["img"] == index]
            per_image.append({"img": index, "mean_lambda": float(np.mean([row["lambda"] for row in selected])),
                              "all_positive": all(row["lambda"] > 0 for row in selected)})
        unanimous = sum(row["all_positive"] for row in per_image)
        group["all_tested_kernels_positive_on_same_image"] = {
            "positive": unanimous, "n_images": 100,
            "clopper_pearson95": cp_interval(unanimous, 100)}
        group["image_mean"] = summary([row["mean_lambda"] for row in per_image])
        group["image_mean"]["bootstrap"] = bootstrap_mean(
            [row["mean_lambda"] for row in per_image], rng)
        group["per_image"] = per_image
        output["groups"][str(t)] = group
    old_map = {(row["img"], row["t"], row["family"], row["theta"]): row["lambda"]
               for row in old["rows"]}
    differences = [{"key": [row["img"], row["t"], row["family"], row["theta"]],
                    "difference": row["lambda"] - old_map[(row["img"], row["t"],
                                                           row["family"], row["theta"])]}
                   for row in new["rows"] if row["img"] < 32]
    max_difference = max(differences, key=lambda row: abs(row["difference"]))
    output["e3_reproduction"] = {"n_pairs": len(differences),
        "max_abs_lambda_difference": max(abs(row["difference"]) for row in differences),
        "threshold": 0.05, "pass": max(abs(row["difference"]) for row in differences) <= 0.05,
        "worst": max_difference, "note": "threshold is not relaxed; see repro diagnostic"}
    output["source_sha256"] = {name: sha256(os.path.join(RESULTS, name))
                               for name in ("real_bsds100_edm.json", "real_bsds_edm.json")}
    path = os.path.join(RESULTS, "real_bsds100_analysis.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[E3]", output["e3_reproduction"])
    for t, group in output["groups"].items():
        print("[t]", t, "raw", group["raw_positive_pairs"], "/", group["raw_pairs"],
              "unanimous", group["all_tested_kernels_positive_on_same_image"],
              "mean", group["image_mean"])
    print("[saved]", path)


if __name__ == "__main__":
    main()
