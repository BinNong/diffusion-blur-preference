r"""Review-5 real-image scaling and physical-operator protocol, frozen before measurement.

R1: measure complete six-operator curves on all 100 official BSDS test images and all 100
    class-balanced official CIFAR-10 test images with EDM/FFHQ-64 at t=.002. Use the seven
    smooth zero-phase references and four R4 constructions (11 shapes, 6600 rows per dataset).
    No generated image is substituted for a real input. CIFAR-10 is a separate real dataset;
    neither its resizing nor a face-trained prior makes this a controlled resolution experiment.
R2: before any new density result, split each real dataset with numpy default_rng(20261224).
    The first 50 permuted indices are fitting images and the remaining 50 are test images.
    Fit one_power exponents using only fitting-image means on the seven references. For every
    shape, calibrate its one anchor at u_rfft=.4 using fitting images only. Predict all four
    non-anchor in-domain points using test-image means only. Also fit all 100 images as a
    separate descriptive full-curve analysis. Repeat with u_full at the identical operators;
    the anchor operator and evaluated rows must not change between coordinate systems.
R3: repeat R2 with an exponent learned on the other real dataset's fitting images, while
    retaining the target dataset's own fitting-image anchor. Report this as cross-dataset
    exponent transfer, not identical-prior or zero-measurement prediction. Report per-shape
    and pooled relative RMSE, MAE/RMSE, and whole-test-image bootstrap intervals. CIFAR-10
    classes are reported separately. BSDS input-spectrum tertiles are descriptive strata,
    not semantic labels or another independent dataset. Nonpositive means are counted, never
    clipped or silently removed from the signed raw measurements.
R4: measure eight direct spatial PSFs on the same 120 generated EDM images as R4 (48 operators,
    5760 rows). Their shapes and direct-versus-zero-phase construction are fixed in
    review5_operators.py. Fit nothing to select these operators. Evaluate each after one measured
    anchor, and report per-shape/category error distributions and leave-one-category-out fits
    over the existing smooth/validation/R4 shapes plus the new stress operators. This broader
    stress analysis is post-hoc with respect to the already known one-power form, not a newly
    independent confirmation of model selection. All nonpositive cases and category failures
    remain visible. Do not infer arbitrary-kernel or shape-population coverage.
R5: use one fixed Rademacher probe per image, shared by sharp and every operator, deterministic
    cuDNN and RK45 rtol=atol=1e-5. Save probes, all q values, both spectral coordinates and
    source hashes. Batch size four changes computation only, not the per-image probe. No sign,
    accuracy or coordinate-equivalence threshold is imposed; failed hypotheses are results.
R6: resumption requires exact configuration, operator-construction and script hashes and unique
    (image,operator) rows. Smoke uses two images and two operators with a smoke_ output prefix;
    it is not scientific data. Existing review-2/3/4 raw JSON files are never overwritten.

Run:
 ./venv2/bin/python repro/sweep_review5_scaling.py --source bsds --suite real --out review5_bsds_scaling.json
 ./venv2/bin/python repro/sweep_review5_scaling.py --source cifar10 --suite real --out review5_cifar10_scaling.json
 ./venv2/bin/python repro/sweep_review5_scaling.py --source generated --suite physical --out review5_physical_kernels.json
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "repro"))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
from edm import load_local_model
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn
from review5_operators import (apply_transfer, base_operators, public_operator,
                               transfer, tuned_physical_operators)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("bsds", "cifar10", "generated"), required=True)
    parser.add_argument("--suite", choices=("real", "physical"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.suite == "real" and args.source == "generated":
        raise ValueError("The real suite requires BSDS or CIFAR-10")
    if args.suite == "physical" and args.source != "generated":
        raise ValueError("The direct-PSF suite uses the fixed generated pool")
    if args.smoke:
        args.out = "smoke_" + os.path.basename(args.out)
    source = {"bsds": ("data/bsds300_real_test_64.pt", "results/bsds300_real_manifest.json", 100),
              "cifar10": ("data/cifar100_test_64.pt", "results/cifar100_test_manifest.json", 100),
              "generated": ("/tmp/pool_ffhq64_256_s0.pt", None, 120)}[args.source]
    pool, provenance, nimg = source
    if args.smoke:
        nimg = 2
    operators = base_operators() if args.suite == "real" else tuned_physical_operators()
    if args.smoke:
        operators = operators[:2]
    if args.suite == "physical":
        if len(operators) != (2 if args.smoke else 48):
            raise RuntimeError("Wrong physical operator count")
        arrays_path = os.path.join(PROJ, "results", args.out.replace(".json", "_operators.npz"))
        if not os.path.exists(arrays_path):
            np.savez(arrays_path, **{"op%03d_kernel" % index: arrays["kernel"]
                                    for index, (_, arrays) in enumerate(operators)})
    images = torch.load(os.path.join(PROJ, pool) if not pool.startswith("/") else pool,
                        map_location="cpu").float()
    if (images.ndim != 4 or images.shape[0] < source[2]
            or tuple(images.shape[1:]) != (3, 64, 64) or not torch.isfinite(images).all()):
        raise RuntimeError("Invalid source image tensor")
    if args.source != "generated" and (float(images.min()) < -1 or float(images.max()) > 1):
        raise RuntimeError("Real input range mismatch")
    if provenance is not None:
        with open(os.path.join(PROJ, provenance)) as handle:
            source_manifest = json.load(handle)
        if source_manifest.get("generated") is not False or source_manifest.get("n") != 100:
            raise RuntimeError("Real-data provenance guard failed")
    images = images[:nimg]
    split = np.random.default_rng(20261224).permutation(source[2])
    probe_generator = torch.Generator(device="cpu").manual_seed(20261224)
    probes = torch.randint(0, 2, (nimg, 3, 64, 64),
                           generator=probe_generator).float() * 2.0 - 1.0
    probe_path = os.path.join(PROJ, "results", args.out.replace(".json", "_probes.pt"))
    if os.path.exists(probe_path):
        stored = torch.load(probe_path, map_location="cpu")
        if not torch.equal(stored, probes):
            raise RuntimeError("Existing probe tensor mismatch")
    else:
        torch.save(probes, probe_path)
    operator_cfg = []
    for index, (record, arrays) in enumerate(operators):
        item = public_operator(record)
        item["op_index"] = index
        operator_cfg.append(item)
    cfg = {"source": args.source, "suite": args.suite, "pool": pool,
           "generated_input": args.source == "generated", "nimg": nimg, "t": .002,
           "operators": operator_cfg, "shape_count": len({op["shape"] for op in operator_cfg}),
           "split_seed": 20261224, "fit_indices": split[:50].tolist(),
           "test_indices": split[50:].tolist(), "trace_seed": 20261224,
           "probe_sha256": sha256(probe_path), "pool_sha256": sha256(
               os.path.join(PROJ, pool) if not pool.startswith("/") else pool),
           "provenance_sha256": None if provenance is None else sha256(
               os.path.join(PROJ, provenance)),
           "rtol": 1e-5, "atol": 1e-5, "method": "RK45", "sigma_max": 80.0,
           "batch_size": 2 if args.smoke else 4, "cudnn_deterministic": True,
           "cudnn_benchmark": False, "smoke": args.smoke,
           "criteria": __doc__, "preregistered": "2026-12-24",
           "script_sha256": sha256(__file__),
           "operators_sha256": sha256(os.path.join(PROJ, "repro", "review5_operators.py"))}
    output = os.path.join(PROJ, "results", args.out)
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("R6 existing config/script mismatch; use a new output")
    else:
        result = {"cfg": cfg, "sharp_q": {}, "rows": [], "complete": False}

    def save():
        temporary = output + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(result, handle, indent=1, allow_nan=False)
        os.replace(temporary, output)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_local_model("edm-ffhq-64x64-uncond-vp.pkl").cuda().eval()
    prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
    ode_flow, _ = get_ode_flow(prior)
    original_randint = torch.randint_like
    start = time.time()
    batch_size = cfg["batch_size"]
    for begin in range(0, nimg, batch_size):
        indices = list(range(begin, min(begin + batch_size, nimg)))
        if all(str(index) in result["sharp_q"] for index in indices):
            continue
        epsilon = probes[indices].cuda()
        sharp = images[indices].cuda()

        def fixed_probe(tensor, low=0, high=2):
            if tensor.shape != epsilon.shape:
                raise RuntimeError("R5 batched probe shape mismatch")
            return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

        torch.randint_like = fixed_probe
        try:
            with torch.no_grad():
                values = likelihood_fn(sharp, ode_flow, t_spans=[80.0, .002],
                                       rtol=1e-5, atol=1e-5, method="RK45")
        finally:
            torch.randint_like = original_randint
        for index, value in zip(indices, values.reshape(-1)):
            if not math.isfinite(float(value)):
                raise RuntimeError("Non-finite sharp q")
            result["sharp_q"][str(index)] = float(value)
        save()
        print("[R5-sharp]", args.source, indices[-1] + 1, "/", nimg,
              "elapsed", round(time.time() - start), flush=True)
        del sharp, epsilon
        torch.cuda.empty_cache()

    expected = nimg * len(operators)
    for op_index, (record, arrays) in enumerate(operators):
        response = transfer(record, arrays, "cuda")
        direct = record["construction"] == "direct_spatial_psf"
        for begin in range(0, nimg, batch_size):
            indices = list(range(begin, min(begin + batch_size, nimg)))
            existing = {row["img"] for row in result["rows"] if row["op_index"] == op_index}
            if any(index in existing for index in indices):
                if not all(index in existing for index in indices):
                    raise RuntimeError("R6 partially duplicated operator batch")
                continue
            epsilon = probes[indices].cuda()
            sharp = images[indices].cuda()
            blurred = apply_transfer(sharp, response, direct)

            def fixed_probe(tensor, low=0, high=2):
                if tensor.shape != epsilon.shape:
                    raise RuntimeError("R5 batched probe shape mismatch")
                return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

            torch.randint_like = fixed_probe
            try:
                with torch.no_grad():
                    values = likelihood_fn(blurred, ode_flow, t_spans=[80.0, .002],
                                           rtol=1e-5, atol=1e-5, method="RK45")
            finally:
                torch.randint_like = original_randint
            for index, value in zip(indices, values.reshape(-1)):
                q_sharp = result["sharp_q"][str(index)]
                q_blur = float(value)
                if not math.isfinite(q_blur):
                    raise RuntimeError("Non-finite blurred q")
                result["rows"].append({"img": index, "op_index": op_index,
                    "shape": record["shape"], "u_rfft": record["u_rfft"],
                    "u_full": record["u_full"], "q_sharp": q_sharp, "q_blur": q_blur,
                    "lambda": q_sharp - q_blur})
            save()
            print("[R5]", args.source, op_index + 1, "/", len(operators), record["id"],
                  len(result["rows"]), "/", expected, "elapsed",
                  round(time.time() - start), flush=True)
            del sharp, blurred, epsilon
            torch.cuda.empty_cache()
        del response
        torch.cuda.empty_cache()
    if len(result["rows"]) != expected or len(result["sharp_q"]) != nimg:
        raise RuntimeError("R6 incomplete raw rows")
    keys = {(row["img"], row["op_index"]) for row in result["rows"]}
    if len(keys) != expected:
        raise RuntimeError("R6 duplicate raw rows")
    result["complete"] = True
    save()
    print("[saved]", output, "rows", expected, "elapsed", round(time.time() - start), flush=True)


if __name__ == "__main__":
    main()
