r"""Review-6 repeated stratified-split sensitivity on completed review-5 raw data.

Keep the original default_rng(20261224) split as the primary result. Evaluate five additional
CIFAR-10 splits with exactly five fitting and five test images per class, and five BSDS splits
stratified by the outcome-independent input-spectrum tertiles (50/50 each time). Seeds are
20261225--20261229. Refit the one_power exponent and one fitting-image anchor within every split
and evaluate both coordinates at the same operators. Save every split, shape error and subgroup
result. These are split-sensitivity checks on the same 100 selected images per dataset, not new
independent samples, new model selection, or Monte-Carlo confidence intervals over all images.
No GPU measurement, positivity clipping or selective split removal is allowed.
"""
import hashlib
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review5_real import (DATASETS, bsds_strata, evaluate, load_dataset,
                                  safe_fit, subgroup_analysis, without_predictors)

SEEDS = [20261225, 20261226, 20261227, 20261228, 20261229]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def cifar_splits(labels):
    output = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        fit, test = [], []
        for label in range(10):
            indices = np.asarray([index for index, value in enumerate(labels) if value == label])
            if len(indices) != 10:
                raise RuntimeError("CIFAR stratification requires ten selected images per class")
            indices = rng.permutation(indices)
            fit.extend(indices[:5].tolist())
            test.extend(indices[5:].tolist())
        output.append({"seed": seed, "fit_indices": sorted(fit), "test_indices": sorted(test),
                       "stratification": "five fit and five test per CIFAR-10 class"})
    return output


def bsds_splits():
    groups, _ = bsds_strata(np.arange(100))
    output = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        fit, test, counts = [], [], {}
        for group_number, name in enumerate(("low", "medium", "high")):
            indices = np.asarray(groups[name]["all_image_indices"])
            count = len(indices) // 2 + (1 if group_number == 0 else 0)
            indices = rng.permutation(indices)
            fit.extend(indices[:count].tolist())
            test.extend(indices[count:].tolist())
            counts[name] = {"fit": count, "test": len(indices) - count}
        if len(fit) != 50 or len(test) != 50:
            raise RuntimeError("BSDS stratified split is not 50/50")
        output.append({"seed": seed, "fit_indices": sorted(fit), "test_indices": sorted(test),
                       "stratification": "input-spectrum tertiles", "group_counts": counts})
    return output


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    return {"count": len(values), "min": float(values.min()),
            "median": float(np.median(values)), "max": float(values.max()),
            "mean": float(values.mean())}


def main():
    loaded = {name: load_dataset(filename) for name, filename in DATASETS.items()}
    labels = [row["label"] for row in json.load(open(
        os.path.join(RESULTS, "cifar100_test_manifest.json")))["records"]]
    planned = {"bsds": bsds_splits(), "cifar10": cifar_splits(labels)}
    output = {"cfg": {"criteria": __doc__, "analysis": "review-6 split sensitivity",
                      "seeds": SEEDS, "script_sha256": sha256(__file__)},
              "by_dataset": {}, "subgroups": {}}
    for dataset, (raw, curves) in loaded.items():
        output["by_dataset"][dataset] = {"splits": [], "summary": {}}
        pooled = {coordinate: [] for coordinate in ("rfft", "full")}
        output["subgroups"][dataset] = []
        for split in planned[dataset]:
            fit_indices = np.asarray(split["fit_indices"])
            test_indices = np.asarray(split["test_indices"])
            if set(fit_indices) & set(test_indices) or len(fit_indices) != 50 or len(test_indices) != 50:
                raise RuntimeError("Invalid stratified split")
            entry = dict(split)
            entry["coordinates"] = {}
            for coordinate in ("rfft", "full"):
                fit, failure = safe_fit(curves, coordinate, fit_indices)
                result = evaluate(fit, curves, coordinate, fit_indices, test_indices)
                item = {"fit": fit, "fit_failure": failure}
                if result is not None and "pooled" in result:
                    item["heldout"] = without_predictors(result)
                    if result["pooled"]["relative_rmse"] is not None:
                        pooled[coordinate].append(result["pooled"]["relative_rmse"])
                    if coordinate == "rfft":
                        if dataset == "cifar10":
                            groups = {str(label): [index for index in test_indices
                                                   if labels[index] == label] for label in range(10)}
                        else:
                            strata, _ = bsds_strata(test_indices)
                            groups = {name: group["test_image_indices"] for name, group in strata.items()}
                        output["subgroups"][dataset].append({
                            "seed": split["seed"],
                            "groups": subgroup_analysis(curves, coordinate, test_indices,
                                                       result["predictors"], groups)})
                else:
                    item["evaluation_failure"] = "No valid positive mean curve"
                entry["coordinates"][coordinate] = item
            output["by_dataset"][dataset]["splits"].append(entry)
        output["by_dataset"][dataset]["summary"] = {
            coordinate: {"pooled_relative_rmse_across_splits": distribution(values),
                         "successful_splits": len(values)}
            for coordinate, values in pooled.items()}
        print("[splits]", dataset, output["by_dataset"][dataset]["summary"], flush=True)
    output["source_sha256"] = {name: sha256(os.path.join(RESULTS, filename))
                               for name, filename in DATASETS.items()}
    destination = os.path.join(RESULTS, "review6_split_sensitivity.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[saved]", destination, flush=True)


if __name__ == "__main__":
    main()
