r"""Validate fixed-step RK4 before any full-curve numerical experiment.

Criteria fixed on 2026-11-17 before running this validation:
V1: on the exact anisotropic Gaussian prior from validate_score_identity_gaussian, the fixed
    Rademacher-probe adaptive DOP853 result must agree with the analytic log-density. Preserve
    the original implementation's known precision as a reference, not a new universal bound.
V2: geometric-grid RK4 at 64/128/256/512/1024/2048 steps must approach that analytic answer.
    Report signed errors and observed order between consecutive refinements. The finest error
    must be <= max(1e-4 nats, four times the adaptive absolute error); if not, do not launch a
    scientific sweep. Report the floating-point floor instead of claiming an order-4 plateau.
V3: compare t=.002 and .2 with the same fixed probe in every solver. RK4 is not a new score
    model or a new terminal approximation. This test is CPU-only and does not occupy the GPU.

Amendment before any case result: the first reference attempt used rtol=atol=1e-10. It ran for
more than ten minutes without finishing the first case and was stopped; no case result was
accepted. The adaptive reference is now DOP853 rtol=atol=1e-8, still stricter than the existing
scientific sweeps. This is a disclosed computational-budget correction, not a tolerance relaxed
after seeing a scientific discrepancy. The analytic answer remains the primary guard.

V4: after correcting the integration direction, also report each RK4-minus-adaptive difference
with the same probe. This is a paired diagnostic with no additional pass threshold; the large
single-probe Gaussian trace error must not be mistaken for a time-integration error.
"""

import hashlib
import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn
from fixed_step_likelihood import likelihood_fixed_step
from validate_score_identity_gaussian import make_S

H = W = 16


def main():
    spectrum = torch.from_numpy(make_S()).to(torch.float64)[None, None]

    def denoiser(x, sigma, *args, **kwargs):
        variance = spectrum + float(sigma) ** 2
        transformed = torch.fft.fft2(x.to(torch.float64), dim=(-2, -1))
        filtered = torch.fft.ifft2(transformed * spectrum / variance, dim=(-2, -1))
        return filtered.real.float()

    def analytic_logp(x, t):
        transformed = torch.fft.fft2(x.to(torch.float64), dim=(-2, -1))
        variance = spectrum + t ** 2
        quadratic = (transformed.abs() ** 2 / variance).sum(dim=(1, 2, 3)) / (H * W)
        logdet = torch.log(2 * np.pi * variance).sum(dim=(1, 2, 3)) * 3
        return (-0.5 * (quadratic + logdet)).numpy()

    torch.manual_seed(20261117)
    images = torch.randn(1, 3, H, W) * 0.2
    epsilon = torch.randint_like(images, low=0, high=2).float() * 2.0 - 1.0
    prior = ScorePrior(denoiser=denoiser)
    ode_flow, _ = get_ode_flow(prior)
    original_randint = torch.randint_like

    def fixed_randint(tensor, low=0, high=2):
        return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

    output = {"cfg": {"criteria": __doc__, "steps": [64, 128, 256, 512, 1024, 2048],
                      "adaptive_rtol": 1e-8, "adaptive_atol": 1e-8,
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "cases": {}, "pass": True}
    for t in (0.002, 0.2):
        try:
            torch.randint_like = fixed_randint
            adaptive_nll = float(likelihood_fn(images, ode_flow, t_spans=[80.0, t],
                                               rtol=1e-8, atol=1e-8, method="DOP853"))
        finally:
            torch.randint_like = original_randint
        exact = float(analytic_logp(images, t)[0])
        adaptive_logp = -adaptive_nll
        adaptive_error = adaptive_logp - exact
        threshold = max(1e-4, 4.0 * abs(adaptive_error))
        rows = []
        for steps in output["cfg"]["steps"]:
            logp = -float(likelihood_fixed_step(images, ode_flow, [80.0, t], steps, epsilon))
            row = {"steps": steps, "logp": logp, "error": logp - exact,
                   "fixed_minus_adaptive": logp - adaptive_logp}
            if rows:
                previous = abs(rows[-1]["error"])
                current = abs(row["error"])
                row["error_ratio_previous_over_current"] = previous / max(current, 1e-300)
                row["observed_order"] = float(np.log2(previous / max(current, 1e-300)))
            rows.append(row)
            print("[V2]", t, steps, "error", row["error"], flush=True)
        output["cases"][str(t)] = {"analytic_logp": exact,
            "adaptive_logp": adaptive_logp, "adaptive_error": adaptive_error,
            "required_max_abs_error": threshold, "rows": rows,
            "pass": abs(rows[-1]["error"]) <= threshold}
        output["pass"] = output["pass"] and output["cases"][str(t)]["pass"]
        print("[V1/V2]", t, "adaptive error", adaptive_error, "threshold", threshold,
              "finest", rows[-1], "pass", output["cases"][str(t)]["pass"], flush=True)
    path = os.path.join(PROJ, "results", "fixed_step_validation.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    if not output["pass"]:
        raise RuntimeError("V2 fixed-step validation failed; no scientific sweep allowed")
    print("[PASS]", path, flush=True)


if __name__ == "__main__":
    main()
