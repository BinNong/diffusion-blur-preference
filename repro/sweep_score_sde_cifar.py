r"""Review-3 closure: independent continuous-time NCSN++ on real CIFAR-10.

Criteria fixed on 2026-11-17 before running this experiment.
S0: require official score_sde_asset.json and matching checkpoint bytes/SHA-256. Load the
    original NCSN++ with official EMA weights, not a surrogate. Require finite q values, native
    32x32 real CIFAR test images in [0,1] (data.centered=False), and sigma>=.01. Use the analytic
    VE guard's drift -sigma*score and terminal N(0,50^2 I).
S1: use the prepared class-balanced first-ten-per-class official test pool (100 images), not
    training images, generated samples, or outcome-selected subsets. Measure Gaussian1, Defocus1,
    Motion3 at sigma=.01,.05,.2. Compare signs, magnitudes and noise dependence, not universal
    scaling or resolution independence. Do not compare native-32 results directly with EDM-64
    without declaring its separate preprocessing.
S2: one Rademacher vector per image is shared by sharp and all three kernels and all three sigma
    values, then retained as a tensor. This differs from the independent-pair default in the EDM
    real sweep. Compute q_sharp once per image/sigma and reuse it for each kernel. Pairing removes
    image-independent constants, not a claim of image-dependent error cancellation.
S3: use deterministic cudnn and adaptive RK45 rtol=atol=1e-5. A separate solver-check arm uses
    DOP853 1e-6 and geometric fixed-step RK4 512 on one image/Gaussian1 at .01 and .2, with the
    same probe. That point check does not certify all curves.
S4: report image-level exact sign intervals and image-cluster mean intervals. Raw image-kernel-
    sigma triples are dependent and not independent Bernoulli trials. No positive-sign threshold
    or universal cross-model conclusion is pre-registered.
S5: resume requires exact config/script match and unique rows. Smoke uses two images and is not
    a scientific result. If the official checkpoint or manifest is missing, refuse to substitute.

Run: ./venv2/bin/python repro/sweep_score_sde_cifar.py --out score_sde_cifar100.json
     ./venv2/bin/python repro/sweep_score_sde_cifar.py --solver-check --out score_sde_solver_check.json
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from edm.prior import likelihood_fn
from fixed_step_likelihood import likelihood_fixed_step
from score_sde_prior import (apply_power_32, kernel_power_32, load_official_model,
                             ve_flow)

KERNELS = (("gaussian", 1.0), ("defocus", 1.0), ("motion", 3.0))
SIGMAS = (0.01, 0.05, 0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--solver-check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.out = "smoke_" + os.path.basename(args.out)
    for name in ("fixed_step_validation.json", "ve_protocol_validation.json"):
        with open(os.path.join(PROJ, "results", name)) as handle:
            validation = json.load(handle)
        if not validation.get("pass"):
            raise RuntimeError("S0 analytic validation did not pass: " + name)
    model, metadata = load_official_model()
    with open(os.path.join(PROJ, "results", "cifar100_test_manifest.json")) as handle:
        provenance = json.load(handle)
    if provenance.get("generated") is not False or provenance.get("n") != 100:
        raise RuntimeError("S1 real CIFAR provenance failed")
    images = torch.load(os.path.join(PROJ, "data", "cifar100_test_32.pt"), map_location="cpu")
    if images.shape != (100, 3, 32, 32) or float(images.min()) < 0 or float(images.max()) > 1:
        raise RuntimeError("S1 native CIFAR input mismatch")
    kernels = KERNELS[:1] if args.solver_check else KERNELS
    sigmas = (0.01, 0.2) if args.solver_check else SIGMAS
    nimg = 1 if args.solver_check else (2 if args.smoke else 100)
    cfg = {"nimg": nimg, "sigmas": list(sigmas),
           "kernels": [{"family": family, "theta": theta} for family, theta in kernels],
           "pool": "data/cifar100_test_32.pt", "generated": False,
           "solver_check": args.solver_check, "smoke": args.smoke,
           "rtol": 1e-5, "atol": 1e-5, "method": "RK45", "sigma_max": 50.0,
           "cudnn_deterministic": True, "cudnn_benchmark": False,
           "model": metadata, "preregistered": "2026-11-17", "criteria": __doc__,
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    output = os.path.join(PROJ, "results", args.out)
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("S5 existing output config/script mismatch")
    else:
        result = {"cfg": cfg, "rows": []}

    def save():
        with open(output, "w") as handle:
            json.dump(result, handle, indent=1)

    torch.manual_seed(20261117)
    torch.cuda.manual_seed(20261117)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model.eval()
    original_randint = torch.randint_like
    power = {(family, theta): kernel_power_32(family, theta).cuda()
             for family, theta in kernels}
    probes = []
    start_time = time.time()

    for index in range(nimg):
        image = images[index:index + 1].cuda().float()
        epsilon = torch.randint_like(image, low=0, high=2).float() * 2.0 - 1.0
        probe_hash = hashlib.sha256(epsilon.detach().cpu().numpy().tobytes()).hexdigest()
        probes.append({"img": index, "probe": epsilon.cpu(), "sha256": probe_hash})

        def fixed_probe(tensor, low=0, high=2):
            return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

        @torch.no_grad()
        def q_value(value, sigma, method="RK45", tolerance=1e-5, steps=None):
            torch.randint_like = fixed_probe
            try:
                if method == "RK4":
                    answer = likelihood_fixed_step(value, lambda x, t: ve_flow(model, x, t),
                                                  [50.0, sigma], steps, epsilon)
                else:
                    answer = likelihood_fn(value, lambda x, t: ve_flow(model, x, t),
                                           t_spans=[50.0, sigma], rtol=tolerance,
                                           atol=tolerance, method=method)
                answer = float(answer.reshape(-1)[0])
                if not math.isfinite(answer):
                    raise RuntimeError("S0 non-finite q")
                return answer
            finally:
                torch.randint_like = original_randint

        for sigma in sigmas:
            q_sharp = q_value(image, sigma)
            for family, theta in kernels:
                key = (index, sigma, family, theta)
                if any((row["img"], row["sigma"], row["family"], row["theta"]) == key
                       for row in result["rows"]):
                    continue
                blurred = apply_power_32(image, power[(family, theta)]).float()
                q_blur = q_value(blurred, sigma)
                record = {"img": index, "raw_test_index": provenance["records"][index]["raw_test_index"],
                          "label": provenance["records"][index]["label"],
                          "sigma": sigma, "family": family, "theta": theta,
                          "u_rfft": float(power[(family, theta)].mean()),
                          "q_sharp": q_sharp, "q_blur": q_blur,
                          "lambda": q_sharp - q_blur, "probe_sha256": probe_hash}
                result["rows"].append(record)
                save()
                print("[S1]", index, sigma, family, "Lambda", record["lambda"],
                      "rows", len(result["rows"]), "elapsed", round(time.time() - start_time), flush=True)
                del blurred
                torch.cuda.empty_cache()
        del image
        torch.cuda.empty_cache()
    if args.solver_check:
        checks = []
        image = images[0:1].cuda().float()
        epsilon = probes[0]["probe"].cuda()
        blurred = apply_power_32(image, power[("gaussian", 1.0)]).float()
        for sigma in sigmas:
            for method, tolerance, steps in (("DOP853", 1e-6, None), ("RK4", None, 512)):
                q_sharp = q_value(image, sigma, method, tolerance, steps)
                q_blur = q_value(blurred, sigma, method, tolerance, steps)
                checks.append({"sigma": sigma, "method": method, "rtol": tolerance,
                               "steps": steps, "q_sharp": q_sharp, "q_blur": q_blur,
                               "lambda": q_sharp - q_blur})
        result["solver_checks"] = checks
    torch.save(probes, output.replace(".json", "_probes.pt"))
    expected = nimg * len(sigmas) * len(kernels)
    if len(result["rows"]) != expected:
        raise RuntimeError("S5 incomplete rows")
    result["complete"] = True
    save()
    print("[saved]", output, "rows", len(result["rows"]), "elapsed",
          round(time.time() - start_time), flush=True)


if __name__ == "__main__":
    main()
