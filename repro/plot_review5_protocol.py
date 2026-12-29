"""Draw the experiment/data-split map; no measurements or fitted values are recomputed."""
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANES = [
    {"label": "Generated inputs",
     "boxes": ["EDM FFHQ-64 samples\n120 for dense curves\n(separate AFHQ pilot)",
               "Seven smooth references\nfit shared exponent\nW2/W8/TK50 estimator audit",
               "Validation: W1/W4/B1/M2\nFrozen: R4C/R4E/R4G/R4S\nStress: eight direct PSFs",
               "Per-shape errors\n23-shape category-CV\nnot arbitrary-kernel coverage"]},
    {"label": "Independent real inputs",
     "boxes": ["All 100 BSDS test images\n100 class-balanced CIFAR-10\ntest images (10 per class)",
               "Same EDM prior\n50 fit / 50 test images\nfixed before measurement",
               "11 shapes x six operators\none fitting-image anchor\nrFFT and full-grid coordinates",
               "Held-out-image prediction\nCIFAR classes + BSDS strata\ncross-dataset exponent transfer"]},
    {"label": "Other priors",
     "boxes": ["100 real FFHQ-256 images\n(training distribution)\nReal BSDS ADM inputs",
               "Official NCSN++ VE\nsigma = .01/.05/.20\nADM constructed VP surrogates",
               "NCSN++: 15-shape scaling\nADM: Gaussian pilot\nnative model conventions",
               "Model-dependence only\nno universal architecture\nor resolution transport"]},
]


def main():
    figure, axis = plt.subplots(figsize=(11.0, 4.8))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    x_positions = [.16, .385, .62, .85]
    width = .19
    colours = ["#e8f1fb", "#e9f6ef", "#fff3e6", "#f2f3f5"]
    edges = ["#337ab7", "#27885c", "#c76b16", "#64676c"]
    for x, title in zip(x_positions, ["Inputs and provenance", "Prior and fitting",
                                      "Evaluation and holdout", "Reported scope"]):
        axis.text(x, .965, title, ha="center", va="center", fontsize=11.2,
                  fontweight="bold", color="#202124")
    y_positions = [.75, .455, .16]
    for lane, y in zip(LANES, y_positions):
        axis.text(.012, y + .145, lane["label"], ha="left", va="center",
                  fontsize=9.4, fontweight="bold", color="#424549")
        for index, (x, text) in enumerate(zip(x_positions, lane["boxes"])):
            box = FancyBboxPatch((x - width / 2, y - .075), width, .19,
                                 boxstyle="round,pad=0.008,rounding_size=0.012",
                                 linewidth=1.1, edgecolor=edges[index], facecolor=colours[index])
            axis.add_patch(box)
            axis.text(x, y + .02, text, ha="center", va="center", fontsize=8.8,
                      color="#202124", linespacing=1.35)
            if index < 3:
                arrow = FancyArrowPatch((x + width / 2 + .006, y + .02),
                                        (x_positions[index + 1] - width / 2 - .006, y + .02),
                                        arrowstyle="-|>", mutation_scale=12, linewidth=1.0,
                                        color="#73767a")
                axis.add_patch(arrow)
    axis.text(.5, .015,
              "All predictions use arithmetic image means and one calibration value per shape; "
              "anchors are excluded from error metrics.",
              ha="center", va="bottom", fontsize=9.4, color="#424549")
    figure.tight_layout(pad=.5)
    for extension in ("pdf", "png"):
        path = os.path.join(PROJ, "paper", "fig_protocol." + extension)
        figure.savefig(path, bbox_inches="tight", facecolor="white", dpi=240)
        print("[saved]", path)
    plt.close(figure)
    path = os.path.join(PROJ, "results", "fig_protocol.json")
    with open(path, "w") as handle:
        json.dump({"lanes": LANES,
                   "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
                  handle, indent=1)
    print("[saved]", path)


if __name__ == "__main__":
    main()
