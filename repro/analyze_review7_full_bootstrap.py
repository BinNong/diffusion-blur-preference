"""Review-7 full-pipeline image bootstrap on frozen real-image measurements.

Before reading sensitivity outcomes, fix 2000 replicates and seed 20261229. Within each original
50-image role, resample fitting and test images independently with replacement. Refit one_power on
seven references, recompute every target fitting-image anchor, and evaluate all 44 target points.
Use identical resampled indices for rFFT/full-grid and reuse each source fit for its transfer arm.
A replicate is excluded from an arm if its fit, any calibration, or any scored test mean is not
positive and finite; no clipping or selective shape removal is allowed. This supplements rather
than replaces the primary fixed-exponent/fixed-anchor intervals. It covers image-role resampling
on the same selected 100 images per dataset, not new independent images, population inference,
Hutchinson probes, ODE integration error, model-form selection, or direct-PSF transport.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review5_real import DATASETS, evaluate, load_dataset, safe_fit

SEED = 20261229
REPLICATES = 2000
ARMS = [("bsds_within", "bsds", "bsds"),
        ("cifar10_within", "cifar10", "cifar10"),
        ("cifar10_to_bsds", "cifar10", "bsds"),
        ("bsds_to_cifar10", "bsds", "cifar10")]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def scored_evaluation(fit, curves, coordinate, fit_indices, test_indices):
    if fit is None:
        return None, None, "exponent fit failure"
    result = evaluate(fit, curves, coordinate, fit_indices, test_indices)
    if result is None or "pooled" not in result:
        return None, None, "evaluation failure"
    failed_shapes = [shape for shape, row in result["per_shape"].items()
                     if "error" in row or row.get("relative_rmse") is None]
    if failed_shapes or result["pooled"]["relative_rmse"] is None:
        return None, None, "calibration or scored-mean failure"
    values = {shape: row["relative_rmse"] for shape, row in result["per_shape"].items()}
    return result["pooled"]["relative_rmse"], values, None


def summary(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not len(values):
        return {"valid_replicates": 0, "mean": None, "sample_sd": None,
                "median": None, "percentile_interval_95": None}
    return {"valid_replicates": int(len(values)), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "median": float(np.median(values)),
            "percentile_interval_95": np.percentile(values, [2.5, 97.5]).tolist()}


def split_descriptives():
    raw = json.load(open(os.path.join(RESULTS, "review6_split_sensitivity.json")))
    output = {}
    for dataset, entry in raw["by_dataset"].items():
        output[dataset] = {}
        for coordinate in ("rfft", "full"):
            values = [split["coordinates"][coordinate]["heldout"]["pooled"]["relative_rmse"]
                      for split in entry["splits"]]
            result = summary(values)
            result.update({"values": values, "count": len(values),
                           "relationship": "Five deterministic partitions of the same selected 100 images; images recur across splits and the splits are not independent datasets."})
            output[dataset][coordinate] = result
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--out", default="review7_full_pipeline_bootstrap.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.replicates = 2
        args.out = "smoke_review7_full_pipeline_bootstrap.json"
    if args.replicates <= 0:
        raise ValueError("The replicate count must be positive")
    loaded = {name: load_dataset(filename) for name, filename in DATASETS.items()}
    primary = json.load(open(os.path.join(RESULTS, "review5_real_scaling_analysis.json")))
    original = {name: {"fit": np.asarray(raw["cfg"]["fit_indices"]),
                       "test": np.asarray(raw["cfg"]["test_indices"])}
                for name, (raw, _) in loaded.items()}
    generators = {name: np.random.default_rng(seed)
                  for name, seed in zip(DATASETS, np.random.SeedSequence(SEED).spawn(len(DATASETS)))}
    records = {name: {coordinate: [] for coordinate in ("rfft", "full")} for name, _, _ in ARMS}
    fits = {name: {coordinate: [] for coordinate in ("rfft", "full")} for name in DATASETS}
    failures = {name: {coordinate: [] for coordinate in ("rfft", "full")} for name, _, _ in ARMS}
    start = time.time()
    for replicate in range(args.replicates):
        sampled = {}
        for name in DATASETS:
            fit_indices = original[name]["fit"][generators[name].integers(0, 50, size=50)]
            test_indices = original[name]["test"][generators[name].integers(0, 50, size=50)]
            sampled[name] = {"fit": fit_indices, "test": test_indices}
        current_fits = {}
        for name, (_, curves) in loaded.items():
            current_fits[name] = {}
            for coordinate in ("rfft", "full"):
                fit, failure = safe_fit(curves, coordinate, sampled[name]["fit"])
                current_fits[name][coordinate] = fit
                fits[name][coordinate].append(None if fit is None else fit["theta"])
        for arm, source, target in ARMS:
            curves = loaded[target][1]
            for coordinate in ("rfft", "full"):
                pooled, per_shape, failure = scored_evaluation(
                    current_fits[source][coordinate], curves, coordinate,
                    sampled[target]["fit"], sampled[target]["test"])
                records[arm][coordinate].append({"pooled": pooled, "per_shape": per_shape})
                if failure is not None:
                    failures[arm][coordinate].append({"replicate": replicate, "reason": failure})
        if (replicate + 1) % 100 == 0 or replicate + 1 == args.replicates:
            print("[progress]", replicate + 1, "/", args.replicates,
                  "seconds", round(time.time() - start, 2), flush=True)
    output = {"cfg": {"criteria": __doc__, "seed": SEED, "replicates": args.replicates,
                      "technical_smoke": bool(args.smoke), "sample_sd_ddof": 1,
                      "fit_and_test_sampling": "independent resampling with replacement within each original disjoint 50-image role",
                      "script_sha256": sha256(__file__)},
              "split_descriptives": split_descriptives(), "arms": {},
              "resampled_fit_theta": fits,
              "source_sha256": {name: sha256(os.path.join(RESULTS, filename))
                                for name, filename in DATASETS.items()}}
    output["source_sha256"].update({
        "review5_real_scaling_analysis.json": sha256(os.path.join(RESULTS, "review5_real_scaling_analysis.json")),
        "review6_split_sensitivity.json": sha256(os.path.join(RESULTS, "review6_split_sensitivity.json"))})
    for arm, source, target in ARMS:
        output["arms"][arm] = {"source": source, "target": target, "coordinates": {}}
        for coordinate in ("rfft", "full"):
            rows = records[arm][coordinate]
            pooled = [row["pooled"] for row in rows]
            result = summary(pooled)
            if source == target:
                point = primary["by_dataset"][target]["coordinates"][coordinate][
                    "heldout"]["pooled"]["relative_rmse"]
            else:
                point = primary["cross_dataset"][target][source][coordinate][
                    "heldout"]["pooled"]["relative_rmse"]
            result.update({
                "primary_point_estimate": point,
                "excluded_replicates": len(pooled) - result["valid_replicates"],
                "failure_records": failures[arm][coordinate],
                "per_shape": {shape: summary([row["per_shape"][shape] if row["per_shape"] is not None else None
                                               for row in rows])
                              for shape in loaded[target][1]},
                "pooled_replicate_values": pooled})
            output["arms"][arm]["coordinates"][coordinate] = result
            print("[full-bootstrap]", arm, coordinate,
                  {key: value for key, value in result.items()
                   if key in {"valid_replicates", "excluded_replicates", "mean", "sample_sd",
                              "median", "percentile_interval_95", "primary_point_estimate"}}, flush=True)
    destination = os.path.join(RESULTS, args.out)
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[saved]", destination, flush=True)


if __name__ == "__main__":
    main()
