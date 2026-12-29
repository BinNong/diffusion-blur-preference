r"""Validate the continuous VE probability-flow protocol before NCSN++ evaluation.

Protocol fixed on 2026-11-17, using the official score_sde_pytorch VESDE definition:
sigma(t)=sigma_min*(sigma_max/sigma_min)^t, zero forward drift and diffusion
sigma*sqrt(2*log(sigma_max/sigma_min)). The reverse probability-flow drift in SDE time is
-d(sigma)/dt * sigma^2 * score(x,sigma). Because d(sigma)/dt=log_ratio*sigma, the drift with
respect to sigma, which is the likelihood integrator's coordinate, is simply -sigma*score.
Terminal density is N(0,sigma_max^2 I).
Earlier adapters used the SDE-time drift directly in the sigma coordinate and produced
non-finite values. Those outputs are rejected. Every value and difference must now be finite
before V1 can pass.
V0: use sigma_min=.01,sigma_max=50 and the exact anisotropic Gaussian score from make_S.
V1: compare the same-probe adaptive DOP853 1e-8 result and geometric RK4 (512 steps) with the
    analytic log-density at sigma=.01 and .2. The fixed-step error must be no larger than
    max(1e-4,4*abs(adaptive error)). Record paired differences and do not interpret a finite
    Hutchinson probe as an exact divergence. This is CPU-only and needs no checkpoint.
V2: the future real model must use data.centered=False ([0,1]) and EMA weights. This analytic
    test validates the ODE protocol only, never the availability or correctness of a checkpoint.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from edm.prior import ScorePrior, likelihood_fn
from fixed_step_likelihood import likelihood_fixed_step
from validate_score_identity_gaussian import make_S

H = W = 16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigma-max", type=float, default=50.0)
    args = parser.parse_args()
    if args.sigma_max <= 0.01:
        raise ValueError("sigma_max must exceed sigma_min")
    spectrum = torch.from_numpy(make_S()).double()[None, None]
    sigma_min, sigma_max = 0.01, args.sigma_max
    log_ratio = np.log(sigma_max / sigma_min)

    def denoiser(x, sigma, *args, **kwargs):
        variance = spectrum + float(sigma) ** 2
        transformed = torch.fft.fft2(x.double(), dim=(-2, -1))
        filtered = torch.fft.ifft2(transformed * spectrum / variance, dim=(-2, -1))
        return filtered.real.float()

    prior = ScorePrior(denoiser=denoiser)

    def ve_flow(x, sigma):
        return -sigma * prior.score(x, sigma)

    def analytic_logp(x, sigma):
        transformed = torch.fft.fft2(x.double(), dim=(-2, -1))
        variance = spectrum + sigma ** 2
        quadratic = (transformed.abs() ** 2 / variance).sum(dim=(1, 2, 3)) / (H * W)
        logdet = torch.log(2 * np.pi * variance).sum(dim=(1, 2, 3)) * 3
        return float((-0.5 * (quadratic + logdet)).numpy()[0])

    torch.manual_seed(20261117)
    images = torch.rand(1, 3, H, W)
    epsilon = torch.randint_like(images, low=0, high=2).float() * 2.0 - 1.0
    original_randint = torch.randint_like

    def fixed_randint(tensor, low=0, high=2):
        return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

    commit = subprocess.check_output(["git", "-C", os.path.join(PROJ, "code", "score_sde_pytorch"),
                                      "rev-parse", "HEAD"], text=True).strip()
    output = {"cfg": {"criteria": __doc__, "sigma_min": sigma_min, "sigma_max": sigma_max,
                      "source_commit": commit,
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "cases": {}, "pass": True}
    for sigma in (sigma_min, 0.2):
        try:
            torch.randint_like = fixed_randint
            adaptive = -float(likelihood_fn(images, ve_flow, t_spans=[sigma_max, sigma],
                                            rtol=1e-8, atol=1e-8, method="DOP853"))
        finally:
            torch.randint_like = original_randint
        fixed = -float(likelihood_fixed_step(images, ve_flow, [sigma_max, sigma], 512, epsilon))
        exact = analytic_logp(images, sigma)
        adaptive_error = adaptive - exact
        fixed_error = fixed - exact
        finite = np.isfinite([adaptive, fixed, exact, adaptive_error, fixed_error]).all()
        passed = bool(finite and abs(fixed_error) <= max(1e-4, 4 * abs(adaptive_error)))
        output["cases"][str(sigma)] = {"analytic_logp": exact,
            "adaptive_logp": adaptive, "fixed_logp": fixed,
            "adaptive_error": adaptive_error, "fixed_error": fixed_error,
            "fixed_minus_adaptive": fixed - adaptive, "pass": passed}
        output["pass"] = output["pass"] and passed
        print("[V1]", sigma, output["cases"][str(sigma)], flush=True)
    filename = ("ve_protocol_validation.json" if args.sigma_max == 50.0
                else "ve_protocol_validation_%g.json" % args.sigma_max)
    path = os.path.join(PROJ, "results", filename)
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    if not output["pass"]:
        raise RuntimeError("VE analytic protocol validation failed")
    print("[PASS]", path, flush=True)


if __name__ == "__main__":
    main()
