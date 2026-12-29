r"""Review-3 closure: complete 100-image BSDS300 test-set density sweep.

Criteria fixed on 2026-11-17 before running this expanded experiment. Existing 32-image raw
JSON is never overwritten. All measurements use the released EDM/FFHQ-64 model at 64x64.
E0: load the prepared real 100-image official test tensor, finite pixels in [-1,1]. Use sorted
    indices start=0,nimg=100, not an EDM-generated pool. Exact terminal terms stay in [0,0.96].
E1: measure eight reference kernels at t=0.002 and Gaussian1/2,Defocus1,Motion3 at t=0.20,
    with independent Hutchinson draws and RK45 rtol=atol=1e-5. Do not assume errors cancel.
E2: use the image, not the image--kernel pair, as the independent statistical unit. Report
    per-kernel and all-tested-kernel sign counts, exact 95% Clopper--Pearson intervals, image
    cluster mean intervals, and separate first-32/new-68 summaries. No positivity threshold or
    claim of population certainty. Pair counts are retained only as raw dependent counts.
E3: compare the repeated first 32 images with the saved real_bsds_edm.json. Require maximum
    absolute paired-Lambda discrepancy <=0.05 nats before treating this as a reproduction of
    the original protocol. This guard comes from the previous B1 repeat (0.0234 nats maximum),
    not from a tolerance chosen after seeing the expanded results. A failure must be explained.
E4: resumable rows must be unique per (image,kernel,t), with all q values retained. A partial
    file may resume only when its complete config and this script's SHA-256 match. No complete
    sweep may be called independent validation of a second natural-image dataset.

Run: ./venv2/bin/python repro/sweep_real_expanded.py --nimg 100 --out real_bsds100_edm.json
Smoke uses two images and always gets a smoke_ output prefix; it is not a scientific result.

Amendment on 2026-11-17 before the full run, after only the two-image smoke was visible:
E3 failed (maximum 0.8828125 nats). check_real_expanded_repro.py found identical Rademacher
probes but a 0.640625-nat range across three ordinary-CUDA repeats; three cudnn-deterministic
repeats were identical. The full protocol therefore sets cudnn.deterministic=True and
benchmark=False. E3 is still evaluated at 0.05 without relaxation and may fail. The first 32
images are then an independent implementation/protocol comparison, not a bitwise reproduction.
No images beyond the smoke pair or new expanded sign results were inspected before this change.
"""

import argparse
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

CKPT = "edm-ffhq-64x64-uncond-vp.pkl"
POOL = "data/bsds300_real_test_64.pt"
SIGMA_MAX = 80.0


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nimg", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--out", default="real_bsds100_edm.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.nimg = 2
        args.out = "smoke_" + os.path.basename(args.out)
    if args.start < 0 or args.nimg < 1 or args.start + args.nimg > 100:
        raise ValueError("Selected images must lie within the 100-image official test pool")
    images = torch.load(os.path.join(PROJ, POOL), map_location="cpu")
    if images.shape != (100, 3, 64, 64) or not torch.isfinite(images).all():
        raise RuntimeError("E0 invalid real-image pool")
    if float(images.min()) < -1.0 or float(images.max()) > 1.0:
        raise RuntimeError("E0 invalid pixel range")
    with open(os.path.join(PROJ, "results", "bsds300_real_manifest.json")) as handle:
        provenance = json.load(handle)
    if provenance.get("generated") is not False or provenance.get("n") != 100:
        raise RuntimeError("E0 provenance guard failed")
    configurations = []
    for t in (0.002, 0.2):
        for family, theta in REFS:
            if t == 0.2 and (family, theta) not in {
                    ("gaussian", 1.0), ("gaussian", 2.0),
                    ("defocus", 1.0), ("motion", 3.0)}:
                continue
            g2 = kernel_power(family, theta).to(torch.float64)[0, 0].cpu()
            g2_full = kernel_power(family, theta, full=True).to(torch.float64)[0, 0].cpu()
            configurations.append({"t": t, "family": family, "theta": theta,
                                   "g2": g2, "u_rfft": float(g2.mean()),
                                   "u_full": float(g2_full.mean())})
    operators = [{key: value for key, value in cfg.items() if key != "g2"}
                 for cfg in configurations]
    cfg = {"checkpoint": CKPT, "pool": POOL, "generated": False,
           "nimg": args.nimg, "start": args.start, "seed": args.seed,
           "operators": operators, "rtol": 1e-5, "atol": 1e-5, "method": "RK45",
           "preregistered": "2026-11-17", "smoke": args.smoke,
           "cudnn_deterministic": True, "cudnn_benchmark": False,
           "criteria": __doc__, "script_sha256": sha256(__file__),
           "pool_sha256": sha256(os.path.join(PROJ, POOL)),
           "manifest_sha256": sha256(os.path.join(PROJ, "results", "bsds300_real_manifest.json"))}
    output = os.path.join(PROJ, "results", args.out)
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("E4 existing output config/script mismatch; use a new output name")
    else:
        result = {"cfg": cfg, "rows": []}

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_local_model(CKPT).cuda().eval()
    prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
    ode_flow, _ = get_ode_flow(prior)

    @torch.no_grad()
    def q_value(image, t):
        return float(likelihood_fn(image, ode_flow, t_spans=[SIGMA_MAX, float(t)],
                                   rtol=1e-5, atol=1e-5, method="RK45").item())

    start_time = time.time()
    expected = args.nimg * len(configurations)
    for offset in range(args.nimg):
        index = args.start + offset
        sharp = images[index:index+1].cuda()
        norm_sharp = sharp.to(torch.float64).square().sum()
        for cfg_item in configurations:
            key = (index, cfg_item["t"], cfg_item["family"], cfg_item["theta"])
            matches = [row for row in result["rows"] if
                       (row["img"], row["t"], row["family"], row["theta"]) == key]
            if len(matches) > 1:
                raise RuntimeError("E4 duplicate row")
            if matches:
                continue
            blurred = apply_power(sharp, cfg_item["g2"].cuda()).to(torch.float32)
            norm_blurred = blurred.to(torch.float64).square().sum()
            terminal = float((norm_sharp-norm_blurred)/(2*SIGMA_MAX**2))
            if not 0 <= terminal <= 0.96 + 1e-7:
                raise RuntimeError("E0 terminal guard failed")
            q_sharp = q_value(sharp, cfg_item["t"])
            q_blur = q_value(blurred, cfg_item["t"])
            row = {"img": index, "source_filename": provenance["records"][index]["filename"],
                   "t": cfg_item["t"], "family": cfg_item["family"], "theta": cfg_item["theta"],
                   "u_rfft": cfg_item["u_rfft"], "u_full": cfg_item["u_full"],
                   "lambda": q_sharp-q_blur, "q_sharp": q_sharp, "q_blur": q_blur,
                   "terminal": terminal}
            result["rows"].append(row)
            with open(output, "w") as handle:
                json.dump(result, handle, indent=1)
            print("[E1]", index, cfg_item["family"], cfg_item["theta"], cfg_item["t"],
                  "Lambda", row["lambda"], "rows", len(result["rows"]), "/", expected,
                  "elapsed", round(time.time()-start_time), flush=True)
            del blurred
            torch.cuda.empty_cache()
        del sharp
        torch.cuda.empty_cache()
    if len(result["rows"]) != expected:
        raise RuntimeError("E4 sweep incomplete")
    result["complete"] = True
    with open(output, "w") as handle:
        json.dump(result, handle, indent=1)
    print("[saved]", output, "rows", len(result["rows"]), "elapsed",
          round(time.time()-start_time), flush=True)


if __name__ == "__main__":
    main()
