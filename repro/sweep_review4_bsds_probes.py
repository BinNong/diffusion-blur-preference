r"""Review-4 BSDS trace-repeat protocol, frozen on 2026-11-24 before execution.

Select eight images without replacement using torch.randperm(seed=20261124) from the official
100-image test pool. For four independent Rademacher repeats, measure eight kernels at t=.002
and Gaussian1/2, Defocus1, Motion3 at t=.20 with deterministic CUDA and RK45 1e-5. Within a
repeat, share the probe across sharp and all operators for that image; across repeats use new
probes. Report per-image/operator sign flips and separate repeat SD/SE summaries by noise level.
No positivity threshold, total uncertainty interval or parameter-stability claim is allowed.
"""
import hashlib
import json
import os
import sys
import time

import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "repro"))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
from review_numeric_checks import REFS, apply_power, kernel_power
from edm import load_local_model
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    output = os.path.join(PROJ, "results", "review4_bsds_probes.json")
    images = torch.load(os.path.join(PROJ, "data", "bsds300_real_test_64.pt"), map_location="cpu")
    generator = torch.Generator().manual_seed(20261124)
    indices = torch.randperm(100, generator=generator)[:8].tolist()
    configurations = []
    for t in [.002, .2]:
        for family, theta in REFS:
            if t == .2 and (family, theta) not in {("gaussian", 1.0), ("gaussian", 2.0),
                                                  ("defocus", 1.0), ("motion", 3.0)}:
                continue
            configurations.append((t, family, theta,
                                   kernel_power(family, theta).to(torch.float64)[0, 0].cpu()))
    cfg = {"indices": indices, "selection_seed": 20261124, "repeats": 4,
           "operators": [{"t": t, "family": f, "theta": theta}
                         for t, f, theta, _ in configurations],
           "rtol": 1e-5, "atol": 1e-5, "method": "RK45", "cudnn_deterministic": True,
           "cudnn_benchmark": False, "criteria": __doc__, "preregistered": "2026-11-24",
           "script_sha256": sha256(__file__),
           "pool_sha256": sha256(os.path.join(PROJ, "data", "bsds300_real_test_64.pt"))}
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("Existing configuration/script mismatch")
    else:
        result = {"cfg": cfg, "rows": []}

    def save():
        with open(output, "w") as handle:
            json.dump(result, handle, indent=1, allow_nan=False)

    torch.manual_seed(20261124)
    torch.cuda.manual_seed(20261124)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_local_model("edm-ffhq-64x64-uncond-vp.pkl").cuda().eval()
    prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
    ode_flow, _ = get_ode_flow(prior)
    original_randint = torch.randint_like
    start = time.time()
    expected = len(indices) * 4 * len(configurations)
    for index in indices:
        sharp = images[index:index + 1].cuda().float()
        for repeat in range(4):
            epsilon = torch.randint_like(sharp, low=0, high=2).float() * 2.0 - 1.0
            probe_hash = hashlib.sha256(epsilon.cpu().numpy().tobytes()).hexdigest()

            def fixed_probe(tensor, low=0, high=2):
                return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

            @torch.no_grad()
            def q_value(value, t):
                torch.randint_like = fixed_probe
                try:
                    return float(likelihood_fn(value, ode_flow, t_spans=[80.0, t],
                                               rtol=1e-5, atol=1e-5, method="RK45").item())
                finally:
                    torch.randint_like = original_randint

            sharp_cache = {}
            for t, family, theta, power in configurations:
                key = (index, repeat, t, family, theta)
                if any((row["img"], row["repeat"], row["t"], row["family"], row["theta"]) == key
                       for row in result["rows"]):
                    continue
                if t not in sharp_cache:
                    sharp_cache[t] = q_value(sharp, t)
                blurred = apply_power(sharp, power.cuda()).float()
                q_blur = q_value(blurred, t)
                result["rows"].append({"img": index, "repeat": repeat, "t": t,
                    "family": family, "theta": theta, "u_rfft": float(power.mean()),
                    "q_sharp": sharp_cache[t], "q_blur": q_blur,
                    "lambda": sharp_cache[t] - q_blur, "probe_sha256": probe_hash})
                save()
                print("[R4-probe]", index, repeat, t, family, theta, len(result["rows"]),
                      "/", expected, "elapsed", round(time.time() - start), flush=True)
                del blurred
        del sharp
        torch.cuda.empty_cache()
    if len(result["rows"]) != expected:
        raise RuntimeError("Incomplete probe repeat sweep")
    result["complete"] = True
    save()
    print("[saved]", output, "rows", expected, "elapsed", round(time.time() - start), flush=True)


if __name__ == "__main__":
    main()
