"""Illustrate the existing real-BSDS density measurements without new inference.

The display set is fixed to the first four sorted official test images (indices 0--3),
with Gaussian sigma=1, Defocus r=1, and Motion L=3 at t=0.002. Selection does not
inspect Lambda or image appearance. The sharp tensor and FFT-filtered pairs use the
same float32 protocol as sweep_real_bsds.py; no denoising or enhancement is applied.
The figure is illustrative only and does not change the 32-image population analysis.
CPU FFT output may differ in float32 rounding from the original GPU sweep; recomputed
terminal terms must agree within 1e-7 nats, and differences are saved for audit.

Run: ./venv2/bin/python repro/plot_real_bsds_examples.py
Outputs: paper/fig_real_bsds.{pdf,png} and results/fig_real_bsds.json.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJ, "repro"))
from review_numeric_checks import apply_power, kernel_power

POOL = os.path.join(_PROJ, "data", "bsds300_real_test_64.pt")
RESULT = os.path.join(_PROJ, "results", "real_bsds_edm.json")
MANIFEST = os.path.join(_PROJ, "results", "bsds300_real_manifest.json")
INDICES = (0, 1, 2, 3)
KERNELS = (("gaussian", 1.0, r"Gaussian $\sigma=1$"),
           ("defocus", 1.0, r"Defocus $r=1$"),
           ("motion", 3.0, r"Motion $L=3$"))


def main():
    with open(RESULT) as handle:
        measurement = json.load(handle)
    with open(MANIFEST) as handle:
        manifest = json.load(handle)
    if (measurement["cfg"]["generated"] is not False
            or measurement["cfg"]["nimg"] != 32
            or manifest["generated"] is not False or manifest["n"] != 100):
        raise RuntimeError("Real-image provenance guard failed")
    images = torch.load(POOL, map_location="cpu", weights_only=True)
    if images.shape != (100, 3, 64, 64) or not torch.isfinite(images).all():
        raise RuntimeError("Invalid real-image tensor")
    if float(images.min()) < -1 or float(images.max()) > 1:
        raise RuntimeError("Invalid pixel range")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8.0})
    fig, axes = plt.subplots(4, 4, figsize=(7.16, 6.48))
    records = []
    for row_index, image_index in enumerate(INDICES):
        source = manifest["records"][image_index]["filename"]
        sharp = images[image_index:image_index+1]
        matched = [r for r in measurement["rows"]
                   if r["img"] == image_index and r["source_filename"] == source
                   and r["t"] == 0.002]
        if len(matched) != 8:
            raise RuntimeError("Expected eight low-noise measurements for image %d" % image_index)
        sharp_u8 = np.rint(((sharp[0].permute(1, 2, 0).numpy()+1)/2).clip(0, 1)*255).astype(np.uint8)
        for column in range(4):
            ax = axes[row_index, column]
            ax.set_axis_off()
            if row_index == 0:
                ax.set_title("Sharp $x$" if column == 0 else KERNELS[column-1][2], pad=5)
            if column == 0:
                ax.imshow(sharp_u8, interpolation="nearest")
                ax.text(0.5, -0.035, "BSDS "+source.removesuffix(".jpg"),
                        transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
                continue
            family, theta, _ = KERNELS[column-1]
            selected = [r for r in matched if r["family"] == family and r["theta"] == theta]
            if len(selected) != 1:
                raise RuntimeError("Missing selected measurement")
            result = selected[0]
            g2 = kernel_power(family, theta).cpu()
            if not torch.isfinite(g2).all():
                raise RuntimeError("Non-finite kernel")
            if (abs(float(g2.mean())-result["u_rfft"]) > 1e-12
                    or abs(float(kernel_power(family, theta, full=True).mean())-result["u_full"]) > 1e-12):
                raise RuntimeError("Kernel/result mismatch")
            blurred = apply_power(sharp, g2).to(torch.float32)
            terminal = float((sharp.to(torch.float64).square().sum()
                              -blurred.to(torch.float64).square().sum())/(2*80.0**2))
            terminal_delta = terminal-result["terminal"]
            if abs(terminal_delta) > 1e-7:
                raise RuntimeError("Image/kernel mismatch: terminal term differs")
            blurred_u8 = np.rint(((blurred[0].permute(1, 2, 0).numpy()+1)/2).clip(0, 1)*255).astype(np.uint8)
            ax.imshow(blurred_u8, interpolation="nearest")
            ax.text(0.5, -0.035, "$u=%.4f$, $\\Lambda=%.1f$" % (result["u_rfft"], result["lambda"]),
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
            records.append({"img": image_index, "source_filename": source,
                            "family": family, "theta": theta, "t": result["t"],
                            "u_rfft": result["u_rfft"], "u_full": result["u_full"],
                            "lambda": result["lambda"], "q_sharp": result["q_sharp"],
                            "q_blur": result["q_blur"], "terminal_saved": result["terminal"],
                            "terminal_recomputed": terminal, "terminal_delta": terminal_delta})
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.045, top=0.95, wspace=0.07, hspace=0.28)
    for extension in ("pdf", "png"):
        fig.savefig(os.path.join(_PROJ, "paper", "fig_real_bsds."+extension),
                    dpi=300, facecolor="white")
    output = {"source": os.path.relpath(RESULT, _PROJ),
              "pool": os.path.relpath(POOL, _PROJ),
              "selection": "fixed first four sorted images; no outcome or appearance selection",
              "display": "RGB [-1,1] mapped to uint8 [0,255]; nearest-neighbour display only",
              "records": records}
    with open(os.path.join(_PROJ, "results", "fig_real_bsds.json"), "w") as handle:
        json.dump(output, handle, indent=1)
    for record in records:
        print(record["source_filename"], record["family"], record["u_rfft"], record["lambda"])
    print("[saved] paper/fig_real_bsds.pdf/.png; results/fig_real_bsds.json")


if __name__ == "__main__":
    main()
