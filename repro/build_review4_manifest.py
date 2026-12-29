"""Build the current review-4 reproduction manifest from completed local artifacts."""
import hashlib
import json
import os

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPTS = [
    "repro/sweep_law_test.py", "repro/analyze_review4_final.py",
    "repro/sweep_review4_ncsn_scaling.py", "repro/analyze_review4_ncsn_scaling.py",
    "repro/sweep_review4_bsds_probes.py", "repro/analyze_review4_bsds_probes.py",
    "repro/plot_review4_operators.py", "repro/plot_fig1.py", "repro/plot_review3_law.py",
    "repro/run_review4_final_test.sh", "repro/run_review4_ncsn_after_test.sh",
    "repro/run_review4_bsds_after_ncsn.sh",
]
RESULTS = [
    "results/review4_final_test.json", "results/review4_final_analysis.json",
    "results/review4_ncsn_scaling.json", "results/review4_ncsn_scaling_analysis.json",
    "results/review4_bsds_probes.json", "results/review4_bsds_probes_analysis.json",
    "results/review4_operator_construction.json", "results/review3_shape_descriptors.json",
    "results/fig_phenomenon.json", "results/fig_scaling_law.json",
    "results/review3_closure_environment.txt", "results/ffhq256_real_manifest.json",
    "results/score_sde_ffhq_asset.json",
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    missing = [path for path in SCRIPTS + RESULTS if not os.path.isfile(os.path.join(PROJ, path))]
    if missing:
        raise RuntimeError("Manifest requires completed artifacts: " + repr(missing))
    for path in ["results/review4_final_test.json", "results/review4_ncsn_scaling.json",
                 "results/review4_bsds_probes.json"]:
        with open(os.path.join(PROJ, path)) as handle:
            raw = json.load(handle)
        expected = {"results/review4_final_test.json": 24,
                    "results/review4_ncsn_scaling.json": 18000,
                    "results/review4_bsds_probes.json": 384}[path]
        if len(raw.get("rows", [])) != expected or (
                path != "results/review4_final_test.json" and not raw.get("complete")):
            raise RuntimeError("Incomplete raw experiment: " + path)
    entries = {path: {"sha256": sha256(os.path.join(PROJ, path)),
                      "bytes": os.path.getsize(os.path.join(PROJ, path))}
               for path in SCRIPTS + RESULTS}
    manifest = {
        "version": "review4-working",
        "immutable_release": None,
        "release_status": "not yet published; v1.0.1 and its Zenodo DOI do not contain this version",
        "experiments": {
            "final_shape_test": {"design": "frozen before measurement", "raw": RESULTS[0],
                                 "judge": RESULTS[1]},
            "ncsn_scaling": {"design": "frozen before measurement", "raw": RESULTS[2],
                             "judge": RESULTS[3]},
            "bsds_trace_repeats": {"design": "frozen before measurement", "raw": RESULTS[4],
                                   "judge": RESULTS[5]},
            "shape_descriptor_permutations": {"design": "post-hoc review-4 statistical analysis"},
        },
        "commands": [
            "./venv2/bin/python repro/sweep_law_test.py --nimg 120 --families R4C R4E R4G R4S --out review4_final_test.json",
            "./venv2/bin/python repro/analyze_review4_final.py",
            "./venv2/bin/python repro/sweep_review4_ncsn_scaling.py",
            "./venv2/bin/python repro/analyze_review4_ncsn_scaling.py",
            "./venv2/bin/python repro/sweep_review4_bsds_probes.py",
            "./venv2/bin/python repro/analyze_review4_bsds_probes.py",
            "./venv2/bin/python repro/plot_review4_operators.py",
        ],
        "files": entries,
    }
    output = os.path.join(PROJ, "results", "review4_repro_manifest.json")
    with open(output, "w") as handle:
        json.dump(manifest, handle, indent=1, allow_nan=False)
    print("[saved]", output, "files", len(entries))


if __name__ == "__main__":
    main()
