r"""Review-5 multiplicity correction for the existing 14-shape descriptor analysis.

Recompute the nine predeclared Spearman permutation tests with their original 10000 permutations
and seed 20261124, requiring exact agreement with saved raw p values before applying Holm's
step-down family-wise adjustment over all nine descriptors. The six descriptors displayed in the
main paper are a subset and must not define the multiplicity family. Keep raw p values, adjusted
p values, category-CV errors and every shape. These remain post-hoc exploratory associations,
not independent confirmation, causal effects or evidence for a universal shape descriptor.
"""
import hashlib
import json
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_shape import regression_summary


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def holm(pvalues):
    ordered = sorted(pvalues, key=lambda key: pvalues[key])
    running = 0.0
    adjusted = {}
    m = len(ordered)
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def main():
    source = os.path.join(RESULTS, "review3_shape_descriptors.json")
    with open(source) as handle:
        old = json.load(handle)
    tests = {key: regression_summary(old["shapes"], key)
             for key in old["descriptor_tests"]}
    raw_p = {}
    for key, new in tests.items():
        previous = old["descriptor_tests"][key]
        if new["spearman_permutation_p_two_sided"] != previous["spearman_permutation_p_two_sided"]:
            raise RuntimeError("Permutation reproduction failed for " + key)
        if new["spearman"] != previous["spearman"]:
            raise RuntimeError("Spearman reproduction failed for " + key)
        raw_p[key] = new["spearman_permutation_p_two_sided"]
    adjusted = holm(raw_p)
    output = {"cfg": {"criteria": __doc__, "analysis": "post-hoc Holm correction",
                      "family_size": len(raw_p), "permutations": 10000,
                      "permutation_seed": 20261124, "script_sha256": sha256(__file__)},
              "descriptor_tests": {}, "category_cv_protocol": {
                  "unit": "shape category, not individual shape or image",
                  "fit": "ordinary least squares intercept and slope on every other category",
                  "prediction": "all shapes in the held-out category; no recalibration using that category",
                  "categories": sorted({row["category"] for row in old["shapes"]}),
                  "transforms": "natural log for radial centroid, radial second moment, tw_lev, tw_od and transition centre; identity otherwise",
                  "loss": "pooled squared log-M residuals over all held-out shapes"},
              "source_sha256": sha256(source)}
    for key, test in tests.items():
        entry = dict(test)
        entry["spearman_permutation_p_raw"] = raw_p[key]
        entry["spearman_permutation_p_holm"] = adjusted[key]
        entry["holm_rejected_at_0p05"] = adjusted[key] < .05
        output["descriptor_tests"][key] = entry
    output["shapes"] = old["shapes"]
    destination = os.path.join(RESULTS, "review5_shape_statistics.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    for key, entry in output["descriptor_tests"].items():
        print("[descriptor]", key, "rho", entry["spearman"], "raw", raw_p[key],
              "Holm", adjusted[key], "CV", entry["leave_category_out_log_rmse"], flush=True)
    print("[saved]", destination, flush=True)


if __name__ == "__main__":
    main()
