r"""Diagnose the failed E3 reproduction guard before the expanded BSDS run.

The measured expanded-smoke discrepancy is 0.8828125 nats, exceeding E3's frozen 0.05-nat
threshold. That failure is not relaxed here. This diagnostic is record-only:
G1: repeat the original image0/Gaussian1/t=.002 pair three times with seed 20261111 and the
    original model-loading order. Save every q and a hash of each actual Rademacher probe.
G2: repeat with cudnn.deterministic=True and benchmark=False. Compare probe identity and
    q/lambda variability to distinguish RNG mismatches from numerical nondeterminism.
G3: compare against the original q values without claiming that a small relative difference
    proves bitwise reproducibility. Do not launch the full 100-image run until this is inspected.
No threshold other than the already-failed E3 is used, and no full-sweep conclusion is drawn.
"""

import hashlib
import json
import os
import sys

import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from edm import load_local_model
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn
from review_numeric_checks import apply_power, kernel_power


def main():
    images = torch.load(os.path.join(PROJ, "data", "bsds300_real_test_64.pt"),
                        map_location="cpu")
    sharp = images[0:1].cuda()
    blurred = apply_power(sharp, kernel_power("gaussian", 1.0).cuda()).float()
    with open(os.path.join(PROJ, "results", "real_bsds_edm.json")) as handle:
        original = json.load(handle)
    reference = next(row for row in original["rows"] if row["img"] == 0
                     and row["family"] == "gaussian" and row["t"] == 0.002)
    output = {"cfg": {"criteria": __doc__, "seed": 20261111,
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "original": {"q_sharp": reference["q_sharp"], "q_blur": reference["q_blur"],
                           "lambda": reference["lambda"]}, "rows": []}
    for deterministic in (False, True):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = False
        for repeat in range(3):
            torch.manual_seed(20261111)
            torch.cuda.manual_seed(20261111)
            model = load_local_model("edm-ffhq-64x64-uncond-vp.pkl").cuda().eval()
            prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
            ode_flow, _ = get_ode_flow(prior)
            probes = []
            original_randint = torch.randint_like

            def recording_randint(tensor, low=0, high=2):
                value = original_randint(tensor, low=low, high=high)
                probes.append(hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest())
                return value

            @torch.no_grad()
            def q_value(image):
                torch.randint_like = recording_randint
                try:
                    return float(likelihood_fn(image, ode_flow, t_spans=[80.0, 0.002],
                                               rtol=1e-5, atol=1e-5, method="RK45").item())
                finally:
                    torch.randint_like = original_randint

            q_sharp = q_value(sharp)
            q_blur = q_value(blurred)
            row = {"deterministic": deterministic, "repeat": repeat,
                   "q_sharp": q_sharp, "q_blur": q_blur,
                   "lambda": q_sharp - q_blur, "probe_sha256": probes,
                   "lambda_minus_original": q_sharp - q_blur - reference["lambda"]}
            output["rows"].append(row)
            print("[G1/G2]", row, flush=True)
            del model, prior, ode_flow
            torch.cuda.empty_cache()
    path = os.path.join(PROJ, "results", "real_expanded_repro_diagnostic.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[saved]", path, flush=True)


if __name__ == "__main__":
    main()
