"""Offline judge for the frozen review-4 BSDS trace repeats; no new measurements."""
import hashlib
import json
import os

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    source = os.path.join(PROJ, "results", "review4_bsds_probes.json")
    with open(source) as handle:
        raw = json.load(handle)
    if not raw.get("complete") or len(raw["rows"]) != 384:
        raise RuntimeError("Expected 384 complete trace-repeat rows")
    output = {"cfg": {"criteria": "Image/operator sign flips and repeat variability only; "
                      "not parameter certainty or a total confidence interval",
                      "source": os.path.basename(source),
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "selected_indices": raw["cfg"]["indices"], "by_noise": {}, "cells": []}
    flip_cells = 0
    for t in [.002, .2]:
        subset = [row for row in raw["rows"] if row["t"] == t]
        output["by_noise"][str(t)] = {
            "rows": len(subset), "positive": sum(row["lambda"] > 0 for row in subset),
            "lambda_min": min(row["lambda"] for row in subset),
            "lambda_max": max(row["lambda"] for row in subset)}
    for index in raw["cfg"]["indices"]:
        for operator in raw["cfg"]["operators"]:
            t, family, theta = operator["t"], operator["family"], operator["theta"]
            values = [row["lambda"] for row in raw["rows"] if row["img"] == index
                      and row["t"] == t and row["family"] == family and row["theta"] == theta]
            if len(values) != 4 or not np.isfinite(values).all():
                raise RuntimeError("Missing or non-finite repeat")
            flips = not (all(value > 0 for value in values) or all(value < 0 for value in values))
            flip_cells += flips
            output["cells"].append({"img": index, "t": t, "family": family, "theta": theta,
                "lambda": values, "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)), "sign_flip": bool(flips)})
    output["sign_flip_cells"] = flip_cells
    output["total_cells"] = len(output["cells"])
    output["source_sha256"] = hashlib.sha256(open(source, "rb").read()).hexdigest()
    destination = os.path.join(PROJ, "results", "review4_bsds_probes_analysis.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[noise]", output["by_noise"])
    print("[sign flips]", flip_cells, "/", len(output["cells"]))
    print("[saved]", destination)


if __name__ == "__main__":
    main()
