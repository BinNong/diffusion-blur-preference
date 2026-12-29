"""Build and verify the current reproduction archive; publication is a separate explicit step.

The archive merges the verified review-2 baseline with current source, results, paper and
selected input tensors. It refuses to build until every review-5 raw experiment and judge and
the review-7 full-pipeline sensitivity analysis are complete. Model weights, credentials, VCS
metadata, caches, smoke outputs and FFHQ images without their per-image attribution metadata are
excluded. FFHQ and AFHQ pools have explicit rebuild commands. A sidecar validation JSON records
strict JSON, manifest, SHA-256 and ZIP CRC checks.
"""
import hashlib
import json
import os
import zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(PROJ, "results", "review2_reproducibility.zip")
OUTPUT = os.path.join(PROJ, "results", "review5_repro_manifest.json")
ARCHIVE = os.path.join(PROJ, "results", "review5_reproducibility.zip")
VALIDATION = os.path.join(PROJ, "results", "review5_archive_validation.json")
RAW_EXPECTED = {"review5_bsds_scaling.json": 6600,
                "review5_cifar10_scaling.json": 6600,
                "review5_physical_kernels.json": 5760}
REQUIRED_ANALYSES = ["review5_real_scaling_analysis.json", "review5_physical_analysis.json",
                     "review5_coordinate_analysis.json", "review5_shape_statistics.json",
                     "review5_operator_validation.json", "review6_split_sensitivity.json",
                     "review7_full_pipeline_bootstrap.json", "review5_anchor_fix_audit.json",
                     "review5_real_scaling_analysis_before_anchor_fix.json",
                     "review5_physical_analysis_before_anchor_fix.json",
                     "review5_coordinate_analysis_before_anchor_fix.json"]
EXCLUDED_NAMES = {".DS_Store", ".env", "install_key.exp", "remote_server.md",
                  "review2_reproducibility.zip", "review5_reproducibility.zip",
                  "review5_repro_manifest.json", "review5_archive_validation.json"}
EXCLUDED_SUFFIXES = (".pkl", ".pem", ".key", ".pyo", ".pyc", ".tmp", ".part")
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "edm_ckpt", "save", "search"}
COMMANDS = {
    "data_preparation": [
        "./venv2/bin/python repro/fetch_real_data.py",
        "./venv2/bin/python repro/prepare_real_images.py",
        "./venv2/bin/python repro/prepare_cifar100.py",
        "./venv2/bin/python repro/prepare_ffhq256.py",
        "./venv2/bin/python repro/make_pool.py --ckpt edm-ffhq-64x64-uncond-vp.pkl --out /tmp/pool_ffhq64_256_s0.pt",
        "./venv2/bin/python repro/make_pool.py --ckpt edm-afhqv2-64x64-uncond-vp.pkl --out /tmp/pool_afhqv2-64x64-vp_256_s0.pt",
    ],
    "primary_gpu_workflows": [
        "bash repro/run_law_n120.sh",
        "bash repro/run_t_n120.sh",
        "bash repro/run_model.sh",
        "./venv2/bin/python repro/review_numeric_checks.py --out review_numeric.json",
        "./venv2/bin/python repro/sweep_real_expanded.py --nimg 100 --out real_bsds100_edm.json",
        "bash repro/run_review3_closure_chain.sh",
        "bash repro/run_adm_full_after_numeric.sh",
        "./venv2/bin/python repro/probe_local_quadratic.py",
        "./venv2/bin/python repro/repro_phaseC_pool20.py --out phaseC_pool20.json",
        "bash repro/run_overblur_indep.sh",
        "./venv2/bin/python repro/sweep_overblur_generalization.py --out overblur_generalization.json",
        "./venv2/bin/python repro/sweep_real_profile.py --out real_bsds_profile.json",
        "bash repro/run_review4_final_test.sh",
        "bash repro/run_review4_ncsn_after_test.sh",
        "bash repro/run_review4_bsds_after_ncsn.sh",
        "bash repro/run_review5_scaling.sh",
    ],
    "offline_analysis": [
        "./venv2/bin/python repro/analyze_review2.py --nboot 2000",
        "CUDA_VISIBLE_DEVICES='' ./venv2/bin/python repro/validate_review2_physics.py",
        "./venv2/bin/python repro/analyze_review3_law.py --nboot 2000",
        "./venv2/bin/python repro/analyze_review3_shape.py",
        "./venv2/bin/python repro/analyze_review4_final.py",
        "./venv2/bin/python repro/analyze_review4_ncsn_scaling.py",
        "./venv2/bin/python repro/analyze_review4_bsds_probes.py",
        "./venv2/bin/python repro/analyze_review5_coordinates.py",
        "./venv2/bin/python repro/analyze_review5_shape.py",
        "./venv2/bin/python repro/analyze_review5_real.py",
        "./venv2/bin/python repro/analyze_review5_physical.py",
        "./venv2/bin/python repro/validate_review5_operators.py",
        "./venv2/bin/python repro/analyze_review6_splits.py",
        "CUDA_VISIBLE_DEVICES='' ./venv2/bin/python repro/analyze_review7_full_bootstrap.py",
        "./venv2/bin/python repro/audit_review5_anchor_fix.py",
        "./venv2/bin/python repro/analyze_real_expanded.py",
        "./venv2/bin/python repro/analyze_score_sde_ffhq.py",
        "./venv2/bin/python repro/analyze_optimizer_closure.py",
        "./venv2/bin/python repro/analyze_overblur_generalization.py",
        "./venv2/bin/python repro/analyze_blur_correction.py",
    ],
    "figures_and_paper": [
        "./venv2/bin/python repro/plot_fig1.py",
        "./venv2/bin/python repro/plot_review3_law.py",
        "./venv2/bin/python repro/plot_review4_operators.py",
        "./venv2/bin/python repro/plot_real_bsds_examples.py",
        "./venv2/bin/python repro/plot_review5_protocol.py",
        "./venv2/bin/python repro/plot_review5_results.py",
        "cd paper && tectonic -X compile --keep-logs main.tex",
        "cd paper && tectonic -X compile --keep-logs supplement.tex",
        "cd paper && tectonic -X compile --keep-logs cover_letter.tex",
        "python3 repro/build_review5_manifest.py --archive",
    ],
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def included(path):
    name = os.path.basename(path)
    if name in EXCLUDED_NAMES or name.endswith(EXCLUDED_SUFFIXES) or name.startswith("smoke_review"):
        return False
    lowered = name.lower()
    if path.startswith("code/") and lowered.endswith((".pt", ".pth", ".ckpt", ".safetensors")):
        return False
    return not ("id_rsa" in lowered or "id_ed25519" in lowered)


def record(path):
    return {"path": os.path.relpath(path, PROJ), "bytes": os.path.getsize(path),
            "sha256": sha256(path)}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    input_path = os.path.join(PROJ, "results", "review5_input_manifest.json")
    with open(input_path) as handle:
        input_manifest = json.load(handle)
    for path, expected in input_manifest["files"].items():
        local = os.path.join(PROJ, path)
        if (not os.path.isfile(local) or os.path.getsize(local) != expected["bytes"]
                or sha256(local) != expected["sha256"]):
            raise RuntimeError("Input tensor hash/size mismatch: " + path)
    for name, expected in RAW_EXPECTED.items():
        path = os.path.join(PROJ, "results", name)
        with open(path) as handle:
            raw = json.load(handle)
        if not raw.get("complete") or len(raw["rows"]) != expected:
            raise RuntimeError("Incomplete review-5 raw experiment: " + name)
    for name in REQUIRED_ANALYSES:
        path = os.path.join(PROJ, "results", name)
        if not os.path.isfile(path):
            raise RuntimeError("Missing completed judge: " + name)
    frozen = json.load(open(os.path.join(PROJ, "results", "review5_protocol_frozen.json")))
    for path, expected in frozen["files_sha256"].items():
        if path not in {"repro/sweep_review5_scaling.py", "repro/review5_operators.py"}:
            continue
        if sha256(os.path.join(PROJ, path)) != expected:
            raise RuntimeError("Frozen review-5 protocol changed: " + path)

    sources = {}
    with zipfile.ZipFile(BASELINE) as baseline:
        if baseline.testzip() is not None:
            raise RuntimeError("Baseline ZIP CRC failure")
        old_manifest = json.loads(baseline.read("results/review2_repro_manifest.json"))
        for entry in old_manifest["files"]:
            path = entry["path"]
            content = baseline.read(path)
            if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise RuntimeError("Baseline hash mismatch: " + path)
            sources[path] = ("baseline", None)
    for directory in ("paper", "repro", "results", "code", "data"):
        root = os.path.join(PROJ, directory)
        if not os.path.isdir(root):
            continue
        for current, directories, files in os.walk(root):
            directories[:] = [name for name in directories if name not in EXCLUDED_DIRS]
            for filename in files:
                path = os.path.join(current, filename)
                relative = os.path.relpath(path, PROJ)
                if included(relative):
                    sources[relative] = ("local", path)
    readme = os.path.join(PROJ, "README.md")
    if os.path.isfile(readme):
        sources["README.md"] = ("local", readme)
    for filename in ("01_bootstrap.sh", "01b_bootstrap_venv.sh", "02_fetch.sh",
                     "02b_fetch.sh", "03_setup_env.sh"):
        path = os.path.join(PROJ, "tools", filename)
        sources[os.path.relpath(path, PROJ)] = ("local", path)
    for required in ["README.md", "results/review5_physical_kernels_probes.pt",
                     "results/review5_physical_kernels_operators.npz",
                     "results/review5_bsds_scaling_probes.pt",
                     "results/review5_cifar10_scaling_probes.pt",
                     "results/review5_environment.txt", "results/review5_protocol_frozen.json",
                     "results/review5_input_manifest.json",
                     "results/review5_coordinate_anchor_before_fix.py.txt",
                     "results/fig_review5_real_results.json",
                     "results/fig_review5_physical_results.json",
                     "paper/main.tex", "paper/supplement.tex", "paper/response_review5.md",
                     "paper/response_review6.md",
                     "code/blind_deblur_diffusion/edm/prior.py",
                     "code/blind_deblur_diffusion/putils/convolution.py"]:
        if required not in sources:
            raise RuntimeError("Required archive entry missing: " + required)
    records = []
    for path in sorted(sources):
        origin, local = sources[path]
        if origin == "local":
            entry = record(local)
        else:
            with zipfile.ZipFile(BASELINE) as baseline:
                content = baseline.read(path)
            entry = {"path": path, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        entry["origin"] = origin
        records.append(entry)
    manifest = {
        "version": "v2.0.1",
        "release": "https://github.com/BinNong/diffusion-blur-preference/releases/tag/v2.0.1",
        "immutable_release": None,
        "release_status": "public versioned GitHub release v2.0.1; archive-preservation metadata are recorded separately",
        "baseline": "review2_reproducibility.zip; every baseline entry is hash-verified before merging",
        "file_count": len(records), "total_bytes": sum(entry["bytes"] for entry in records),
        "files": records, "commands": COMMANDS,
        "environment": "results/review5_environment.txt",
        "checkpoint_hashes": ["results/review2_edm_checkpoint_sha256.txt",
                              "results/external_assets.json", "results/score_sde_ffhq_asset.json"],
        "image_provenance": ["results/bsds300_real_manifest.json",
                             "results/cifar100_test_manifest.json", "results/ffhq256_real_manifest.json"],
        "external_inputs": {
            "ffhq": {"included": False, "prepare": "./venv2/bin/python repro/prepare_ffhq256.py",
                     "reason": "Use the pinned source shard and retain original per-image attribution metadata; only hashes and preprocessing are supplied here."},
            "generated_afhqv2": {"included": False,
                "prepare": COMMANDS["data_preparation"][-1],
                "reason": "The former temporary pool was not present at archive time; rebuild from the pinned external checkpoint."},
            "model_weights": {"included": False, "reason": "Only official URLs, revisions and SHA-256 values are recorded."},
        },
        "notes": [
            "Run GPU workflows serially; scripts target the documented Linux/CUDA environment.",
            "Absolute /tmp pool paths are reconstructed by data_preparation commands; no credentials are required in the archive.",
            "Frozen and post-hoc protocols are labelled in their scripts and result configs.",
            "Integrity checks are not independent reproduction by a second author or a public immutable archive.",
        ],
    }
    with open(OUTPUT, "w") as handle:
        json.dump(manifest, handle, indent=1, allow_nan=False)
    validation = {"manifest": {"file_count": len(records), "total_bytes": manifest["total_bytes"]},
                  "strict_json": {}, "archive_created": False, "archive_crc": None,
                  "archive_sha256": None, "archive_bytes": None}
    for name in list(RAW_EXPECTED) + REQUIRED_ANALYSES + ["review5_protocol_frozen.json"]:
        with open(os.path.join(PROJ, "results", name)) as handle:
            json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError("Non-standard JSON constant: " + value)))
        validation["strict_json"][name] = True
    print("[saved]", OUTPUT, "files", len(records), "bytes", manifest["total_bytes"], flush=True)
    if args.archive:
        with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in ["results/review5_repro_manifest.json"] + sorted(sources):
                info = zipfile.ZipInfo(path, date_time=(2026, 12, 24, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                origin, local = sources.get(path, ("local", OUTPUT))
                if origin == "baseline":
                    with zipfile.ZipFile(BASELINE) as baseline:
                        content = baseline.read(path)
                else:
                    with open(local, "rb") as handle:
                        content = handle.read()
                archive.writestr(info, content)
        with zipfile.ZipFile(ARCHIVE) as archive:
            corrupt = archive.testzip()
            if corrupt is not None:
                raise RuntimeError("Archive CRC failure: " + corrupt)
            for entry in records:
                content = archive.read(entry["path"])
                if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
                    raise RuntimeError("Archive hash mismatch: " + entry["path"])
        validation.update({"archive_created": True, "archive_crc": True,
                           "archive_sha256": sha256(ARCHIVE), "archive_bytes": os.path.getsize(ARCHIVE),
                           "archive_entry_count": len(records) + 1})
        print("[saved and verified]", ARCHIVE, validation["archive_bytes"], flush=True)
    with open(VALIDATION, "w") as handle:
        json.dump(validation, handle, indent=1, allow_nan=False)
    print("[saved]", VALIDATION, flush=True)


if __name__ == "__main__":
    main()
