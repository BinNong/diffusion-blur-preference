"""Render the exact zero-phase circular spatial operators; no new measurements."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
PAPER = os.path.join(PROJ, "paper")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_shape import raw_spectrum
from sweep_law_test import halfplane, make_profile, tune_rc


def main():
    with open(os.path.join(RESULTS, "sweep_law_n120.json")) as handle:
        validation = json.load(handle)
    definitions = {"R4C": ("r4_cosine", 3.0), "R4E": ("r4_exprat", 1.0),
                   "R4G": ("r4_gompertz", 1.0), "R4S": ("r4_smoothstep", 1.0)}
    keys = [("gaussian", 1.0), "W2", "W8", "TK50", "R4C", "R4E", "R4G", "R4S"]
    labels = ["Gaussian 1", "W2", "W8", "TK50", "R4C", "R4E", "R4G", "R4S"]
    fig, axes = plt.subplots(2, 4, figsize=(10.2, 5.0), constrained_layout=True)
    audit = {"construction": "ifftshift(irfft(sqrt(g2))) on the 64x64 circular grid",
             "phase": "zero", "operators": {}}
    for axis, key, label in zip(axes.flat, keys, labels):
        if key in definitions:
            kind, par = definitions[key]
            power = make_profile(kind, par, tune_rc(kind, par, halfplane(), .92), halfplane())
        else:
            power = raw_spectrum(key, None, validation)
        kernel = np.fft.fftshift(np.fft.irfft2(np.sqrt(power), s=(64, 64))).real
        centre = kernel[24:41, 24:41]
        scale = np.max(np.abs(centre))
        image = np.arcsinh(centre / max(scale * 1e-4, 1e-15))
        limit = np.max(np.abs(image))
        axis.imshow(image, cmap="RdBu", vmin=-limit, vmax=limit, interpolation="nearest")
        axis.set_title(label, fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
        audit["operators"][str(key)] = {
            "dc_power": float(power[0, 0]), "power_min": float(power.min()),
            "power_max": float(power.max()), "kernel_min": float(kernel.min()),
            "kernel_sum": float(kernel.sum()), "negative_l1_fraction": float(
                -kernel[kernel < 0].sum() / np.abs(kernel).sum()),
            "outside_centre17_l1_fraction": float(
                (np.abs(kernel).sum() - np.abs(centre).sum()) / np.abs(kernel).sum())}
    fig.supxlabel("Centre 17x17 samples; signed asinh display, blue positive and red negative",
                  fontsize=9)
    fig.savefig(os.path.join(PAPER, "fig_operator_construction.pdf"))
    fig.savefig(os.path.join(PAPER, "fig_operator_construction.png"), dpi=220)
    with open(os.path.join(RESULTS, "review4_operator_construction.json"), "w") as handle:
        json.dump(audit, handle, indent=1, allow_nan=False)
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
