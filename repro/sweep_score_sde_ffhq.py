r"""Review-3 closure: independent continuous VE prior on native real FFHQ-256.

Criteria fixed on 2026-11-18 before running this experiment.
F0: require the pinned official google/ncsnpp-ffhq-256 checkpoint and its SHA-256. Use the
    official Diffusers UNet2DModel/ScoreSdeVePipeline score convention, input [0,1], and the
    actual scheduler sigma_max=380. Use the validated drift -sigma*score and terminal N(0,380^2 I).
F1: use the last 100 images of the first pinned merkol/ffhq-256 shard, real training-distribution
    FFHQ rather than generated samples or a claimed held-out split. Measure Gaussian1, Defocus1,
    Motion3 at sigma=.01,.05,.2. Report signs, magnitudes and noise dependence only; do not equate
    native-256 u values or Lambda/N with controlled-resolution effects or universal scaling.
F2: use one Rademacher probe per image, shared by sharp/all kernels/all sigmas, and save the raw
    tensor. Compute q_sharp once per image/sigma and reuse it for each kernel. Use deterministic
    cudnn and RK45 1e-5; save every q and Lambda. The sharing protocol is not claimed to cancel
    image-dependent errors.
F3: require image-level exact sign intervals and whole-image cluster means. The 900 triples are
    dependent, not independent Bernoulli trials. No positive-sign threshold or universal model
    conclusion is pre-registered. The model/training-distribution provenance remains explicit.
F4: a separate point check uses DOP853 1e-6 and fixed-step RK4 512 on one image/Gaussian1 at
    .01 and .2 with the same probe. It does not certify the full curves. Resume requires exact
    config/script match; smoke uses two images and is not a scientific result.

Run: ./venv2/bin/python repro/sweep_score_sde_ffhq.py --out score_sde_ffhq100.json
     ./venv2/bin/python repro/sweep_score_sde_ffhq.py --solver-check --out score_sde_ffhq_solver.json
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
from score_sde_ffhq_prior import (apply_power, kernel_power_256, load_ffhq_model,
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
    for name in ("fixed_step_validation.json", "ve_protocol_validation_380.json"):
        with open(os.path.join(PROJ, "results", name)) as handle:
            validation = json.load(handle)
        if not validation.get("pass"):
            raise RuntimeError("F0 required analytic validation failed: " + name)
    model, metadata = load_ffhq_model()
    with open(os.path.join(PROJ, "results", "ffhq256_real_manifest.json")) as handle:
        provenance = json.load(handle)
    if provenance.get("generated") is not False or provenance.get("n") != 100:
        raise RuntimeError("F1 real FFHQ provenance failed")
    images = torch.load(os.path.join(PROJ, "data", "ffhq256_real_pool.pt"), map_location="cpu")
    if images.shape != (100, 3, 256, 256) or float(images.min()) < 0 or float(images.max()) > 1:
        raise RuntimeError("F1 native FFHQ input mismatch")
    kernels = KERNELS[:1] if args.solver_check or args.smoke else KERNELS
    sigmas = (0.01, 0.2) if args.solver_check or args.smoke else SIGMAS
    nimg = 1 if args.solver_check else (2 if args.smoke else 100)
    cfg = {"nimg": nimg, "sigmas": list(sigmas),
           "kernels": [{"family": family, "theta": theta} for family, theta in kernels],
           "pool": "data/ffhq256_real_pool.pt", "generated": False,
           "not_independent_holdout": True, "solver_check": args.solver_check,
           "smoke": args.smoke, "rtol": 1e-5, "atol": 1e-5, "method": "RK45",
           "sigma_max": 380.0, "cudnn_deterministic": True, "cudnn_benchmark": False,
           "model": metadata, "preregistered": "2026-11-18", "criteria": __doc__,
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    output = os.path.join(PROJ, "results", args.out)
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("F4 existing config/script mismatch")
    else:
        result = {"cfg": cfg, "rows": []}

    def save():
        with open(output, "w") as handle:
            json.dump(result, handle, indent=1)

    torch.manual_seed(20261118)
    torch.cuda.manual_seed(20261118)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model.eval()
    original_randint = torch.randint_like
    power = {(family, theta): kernel_power_256(family, theta).cuda()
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
                                                  [380.0, sigma], steps, epsilon)
                else:
                    answer = likelihood_fn(value, lambda x, t: ve_flow(model, x, t),
                                           t_spans=[380.0, sigma], rtol=tolerance,
                                           atol=tolerance, method=method)
                answer = float(answer.reshape(-1)[0])
                if not math.isfinite(answer):
                    raise RuntimeError("F0 non-finite q")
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
                blurred = apply_power(image, power[(family, theta)]).float()
                q_blur = q_value(blurred, sigma)
                record = {"img": index, "shard_index": provenance["records"][index]["shard_index"],
                          "sigma": sigma, "family": family, "theta": theta,
                          "u_rfft": float(power[(family, theta)].mean()),
                          "q_sharp": q_sharp, "q_blur": q_blur,
                          "lambda": q_sharp - q_blur, "probe_sha256": probe_hash}
                result["rows"].append(record)
                save()
                print("[F1]", index, sigma, family, "Lambda", record["lambda"],
                      "rows", len(result["rows"]), "elapsed", round(time.time() - start_time), flush=True)
                del blurred
                torch.cuda.empty_cache()
        torch.save(probes, output.replace(".json", "_probes.pt"))
        del image
        torch.cuda.empty_cache()
    if args.solver_check:
        checks = []
        image = images[0:1].cuda().float()
        blurred = apply_power(image, power[("gaussian", 1.0)]).float()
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
        raise RuntimeError("F4 incomplete rows")
    result["complete"] = True
    save()
    print("[saved]", output, "rows", len(result["rows"]), "elapsed",
          round(time.time() - start_time), flush=True)


if __name__ == "__main__":
    main()
