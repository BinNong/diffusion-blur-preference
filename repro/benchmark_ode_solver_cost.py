"""Measure ODE solver cost and paired Lambda discrepancy before full-curve scheduling.

Record-only diagnostic fixed on 2026-11-18. Use one generated image, W2's first stored operator,
and the exact Rademacher probe saved by the completed ODE smoke. Compare DOP853 rtol=atol=1e-4
and 1e-5 against the already measured 1e-6 smoke point. Save every q, Lambda and elapsed time.
This is a computational-budget diagnostic, not a new accuracy threshold or a scientific sweep.
The full curve protocol must disclose whichever tolerance is chosen; the strict smoke point is
not silently promoted to a full-curve guarantee.
"""

import hashlib
import json
import os
import sys
import time

import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from edm import load_local_model
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn
from sweep_law_stability import operators as law_operators


def main():
    torch.manual_seed(20261113)
    torch.cuda.manual_seed(20261113)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_local_model("edm-ffhq-64x64-uncond-vp.pkl").cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
    ode_flow, _ = get_ode_flow(prior)
    images = torch.load("/tmp/pool_ffhq64_256_s0.pt", map_location="cuda")[:1].float()
    with open(os.path.join(PROJ, "results", "smoke_ode_closure_smoke_probes.pt"),
              "rb") as handle:
        probes = torch.load(handle, map_location="cuda")
    epsilon = probes["rademacher:0"].float()
    u, power = law_operators()["W2"][0]
    gate = torch.from_numpy(power).cuda()[None, None]
    blurred = torch.fft.irfft2(torch.fft.rfft2(images.double(), dim=(-2, -1))
                               * gate.sqrt(), s=(64, 64), dim=(-2, -1)).float()
    original_randint = torch.randint_like

    @torch.no_grad()
    def q_value(image, tolerance):
        def fixed(tensor, low=0, high=2):
            return ((epsilon + 1.0) / 2.0).to(tensor.dtype)
        torch.randint_like = fixed
        started = time.time()
        try:
            value = float(likelihood_fn(image, ode_flow, t_spans=[80.0, 0.002],
                                        rtol=tolerance, atol=tolerance, method="DOP853").item())
            return value, time.time() - started
        finally:
            torch.randint_like = original_randint

    with open(os.path.join(PROJ, "results", "smoke_ode_closure_smoke.json")) as handle:
        smoke = json.load(handle)
    strict = next(row for row in smoke["rows"] if row["case_id"] == "dop853_probe0_tol1e-06")
    strict_lambda = strict["families"]["W2"][0]["lambda"][0]
    result = {"cfg": {"criteria": __doc__, "u": u,
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "strict_reference_lambda": strict_lambda, "rows": []}
    for tolerance in (1e-4, 1e-5):
        q_sharp, sharp_seconds = q_value(images, tolerance)
        q_blur, blur_seconds = q_value(blurred, tolerance)
        row = {"tolerance": tolerance, "q_sharp": q_sharp, "q_blur": q_blur,
               "lambda": q_sharp-q_blur, "sharp_seconds": sharp_seconds,
               "blur_seconds": blur_seconds, "lambda_minus_strict": q_sharp-q_blur-strict_lambda}
        result["rows"].append(row)
        print("[cost]", row, flush=True)
        path = os.path.join(PROJ, "results", "ode_solver_cost.json")
        with open(path, "w") as handle:
            json.dump(result, handle, indent=1)
    print("[saved]", path, flush=True)


if __name__ == "__main__":
    main()
