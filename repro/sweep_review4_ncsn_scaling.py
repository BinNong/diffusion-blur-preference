r"""Review-4 NCSN++ scaling protocol, frozen before execution on 2026-11-24.

Use the pinned official continuous-VE model and 100 real training-distribution FFHQ-256 images.
At sigma=.01 and .20, measure seven smooth physical training shapes, W1/W4/B1/M2 validation
shapes, and the four final R4 shapes. Each shape has the same six zero-phase circular operators
as the EDM protocol. One probe per image is shared across all operators/noise levels. The model
form is fixed to one_power before any result; refit exponents within each noise level and report
training fit, per-shape validation/final errors and noise drift. No positivity or accuracy
threshold is used and no cross-resolution or held-out-dataset claim is allowed.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import SMOOTH
from edm.prior import likelihood_fn
from score_sde_ffhq_prior import apply_power, kernel_power_256, load_ffhq_model, ve_flow
from sweep_law_test import make_profile, tune_rc

SIGMAS = [.01, .2]
SYNTHETIC = [("W1", "weibull", 1.0), ("W4", "weibull", 4.0),
             ("B1", "butterworth", 1.0), ("M2", "twoscale", 5.0),
             ("R4C", "r4_cosine", 3.0), ("R4E", "r4_exprat", 1.0),
             ("R4G", "r4_gompertz", 1.0), ("R4S", "r4_smoothstep", 1.0)]
TARGETS = [.35, .60, .85]
BETAS = [.3, .7]


def radial256():
    values = np.fft.fftfreq(256) * 256
    xx, yy = np.meshgrid(values, values, indexing="ij")
    radius = np.sqrt(xx ** 2 + yy ** 2)[:, :129]
    return radius / radius.max()


def operators():
    result = []
    for key in SMOOTH:
        base = kernel_power_256(*key).cpu().numpy().squeeze()
        for index, beta in enumerate(TARGETS + BETAS + [.92]):
            beta = beta / .92 if index < 3 else beta
            result.append((f"{key[0]}/{key[1]:g}", key[0], key[1], beta,
                           (1.0 - beta) + beta * base))
    radius = radial256()
    for family, kind, par in SYNTHETIC:
        scale = tune_rc(kind, par, radius, .92)
        base = make_profile(kind, par, scale, radius)
        for index, beta in enumerate(TARGETS + BETAS + [.92]):
            beta = beta / .92 if index < 3 else beta
            result.append((family, family, float(par), beta, (1.0 - beta) + beta * base))
    return result


def main():
    output = os.path.join(PROJ, "results", "review4_ncsn_scaling.json")
    model, metadata = load_ffhq_model()
    images = torch.load(os.path.join(PROJ, "data", "ffhq256_real_pool.pt"), map_location="cpu")
    ops = operators()
    cfg = {"nimg": 100, "sigmas": SIGMAS, "operators": len(ops), "shape_count": 15,
           "model": metadata, "pool": "data/ffhq256_real_pool.pt", "generated": False,
           "not_independent_holdout": True, "rtol": 1e-5, "atol": 1e-5, "method": "RK45",
           "sigma_max": 380.0, "trace_seed": 20261118, "criteria": __doc__,
           "preregistered": "2026-11-24", "script_sha256": hashlib.sha256(
               open(__file__, "rb").read()).hexdigest()}
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("Existing configuration or script hash differs")
    else:
        result = {"cfg": cfg, "rows": []}

    def save():
        with open(output, "w") as handle:
            json.dump(result, handle, indent=1, allow_nan=False)

    torch.manual_seed(cfg["trace_seed"])
    torch.cuda.manual_seed(cfg["trace_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model.eval()
    original_randint = torch.randint_like
    probes = []
    start = time.time()
    for index in range(100):
        image = images[index:index + 1].cuda().float()
        epsilon = torch.randint_like(image, low=0, high=2).float() * 2.0 - 1.0
        probe_hash = hashlib.sha256(epsilon.detach().cpu().numpy().tobytes()).hexdigest()
        probes.append({"img": index, "probe": epsilon.cpu(), "sha256": probe_hash})

        def fixed_probe(tensor, low=0, high=2):
            return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

        @torch.no_grad()
        def q_value(value, sigma):
            torch.randint_like = fixed_probe
            try:
                answer = likelihood_fn(value, lambda x, t: ve_flow(model, x, t),
                                       t_spans=[380.0, sigma], rtol=1e-5, atol=1e-5,
                                       method="RK45")
                answer = float(answer.reshape(-1)[0])
                if not math.isfinite(answer):
                    raise RuntimeError("Non-finite NCSN++ q")
                return answer
            finally:
                torch.randint_like = original_randint

        for sigma in SIGMAS:
            q_sharp = q_value(image, sigma)
            for op_index, (op_id, family, theta, beta, power) in enumerate(ops):
                key = (index, sigma, op_index)
                if any((row["img"], row["sigma"], row["op_index"]) == key
                       for row in result["rows"]):
                    continue
                gate = torch.from_numpy(power).cuda()[None, None]
                blurred = apply_power(image, gate).float()
                q_blur = q_value(blurred, sigma)
                result["rows"].append({"img": index, "sigma": sigma, "op_index": op_index,
                    "op_id": op_id, "family": family, "theta": theta, "beta": beta,
                    "u_rfft": float(power.mean()), "q_sharp": q_sharp, "q_blur": q_blur,
                    "lambda": q_sharp - q_blur, "probe_sha256": probe_hash})
                save()
                print("[R4-NCSN]", index, sigma, op_id, len(result["rows"]), "/",
                      100 * len(SIGMAS) * len(ops), "elapsed", round(time.time() - start),
                      flush=True)
                del blurred, gate
        torch.save(probes, output.replace(".json", "_probes.pt"))
        del image
        torch.cuda.empty_cache()
    expected = 100 * len(SIGMAS) * len(ops)
    if len(result["rows"]) != expected:
        raise RuntimeError("Incomplete NCSN++ scaling rows")
    result["complete"] = True
    save()
    print("[saved]", output, "rows", expected, "elapsed", round(time.time() - start), flush=True)


if __name__ == "__main__":
    main()
