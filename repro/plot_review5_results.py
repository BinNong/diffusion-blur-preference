"""Plot completed review-5 judges without refitting or new model evaluation."""
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
PAPER = os.path.join(PROJ, "paper")
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#5f6368"
REAL_SHAPES = ["R4C", "R4S"]
PHYSICAL_SHAPES = ["R5MO", "R5MA", "R5GA", "R5DO", "R5DE", "R5ML", "R5MD", "R5AO"]
plt.rcParams.update({"font.size": 11.5, "axes.labelsize": 11.0, "axes.titlesize": 11.5,
                     "legend.fontsize": 10.0, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "axes.grid": True,
                     "grid.color": "#e8eaed", "grid.linewidth": 0.5, "figure.dpi": 200,
                     "savefig.dpi": 240, "axes.spines.top": False, "axes.spines.right": False})


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_json(name):
    with open(os.path.join(RESULTS, name)) as handle:
        return json.load(handle)


def checked_curve(entry, expected_points=None):
    if "error" in entry:
        raise RuntimeError("Cannot hide failed shape prediction: " + entry["error"])
    result = {key: entry[key] for key in ("u", "observed", "predicted", "relative_rmse")}
    lengths = {len(result[key]) for key in ("u", "observed", "predicted")}
    if len(lengths) != 1 or (expected_points is not None and lengths != {expected_points}):
        raise RuntimeError("Unexpected non-anchor curve point count")
    values = np.asarray(result["observed"] + result["predicted"], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise RuntimeError("Curve contains nonpositive or nonfinite values")
    return result


def draw_curve(axis, curve, title, observed_label="Held-out image mean",
               prediction_label="One-anchor prediction"):
    u = np.asarray(curve["u"])
    observed = np.asarray(curve["observed"])
    predicted = np.asarray(curve["predicted"])
    axis.plot(u, observed, "o", color=BLUE, ms=4.6, label=observed_label)
    axis.plot(u, predicted, "--s", color=ORANGE, lw=1.25, ms=3.8,
              label=prediction_label)
    axis.set(xscale="log", xlim=(.125, .80), xlabel="Retained rFFT-grid power $u$",
             ylabel=r"$\bar\Lambda$ (nats)", title=title)
    axis.set_xticks([.15, .4, .7])
    axis.set_xticklabels(["0.15", "0.4", "0.7"])
    axis.minorticks_off()
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))


def save_figure(figure, stem):
    os.makedirs(PAPER, exist_ok=True)
    for extension in ("pdf", "png"):
        path = os.path.join(PAPER, stem + "." + extension)
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        print("[saved]", path, flush=True)
    plt.close(figure)


def real_figure(analysis):
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.1))
    output = {"cfg": {"plot": "review5 real held-out curves", "coordinate": "rfft",
                      "selection": "two predeclared frozen R4 shapes per dataset; all 11 shapes remain in the error tables"},
              "source_sha256": sha256(os.path.join(RESULTS, "review5_real_scaling_analysis.json")),
              "datasets": {}}
    labels = {"bsds": "BSDS", "cifar10": "CIFAR-10"}
    panel = 0
    for dataset in ("bsds", "cifar10"):
        entry = analysis["by_dataset"][dataset]["coordinates"]["rfft"]
        output["datasets"][dataset] = {"pooled": entry["heldout"]["pooled"],
                                       "bootstrap": entry["bootstrap"], "shapes": {}}
        for shape in REAL_SHAPES:
            curve = checked_curve(entry["heldout"]["per_shape"][shape], expected_points=4)
            output["datasets"][dataset]["shapes"][shape] = curve
            title = "(%s) %s / %s: %.2f%% relative RMSE" % (
                chr(ord("a") + panel), labels[dataset], shape, 100 * curve["relative_rmse"])
            draw_curve(axes.flat[panel], curve, title)
            panel += 1
    axes.flat[0].legend(frameon=False, loc="upper right")
    figure.tight_layout(w_pad=1.6, h_pad=1.8)
    save_figure(figure, "fig_review5_real_results")
    output["script_sha256"] = sha256(__file__)
    path = os.path.join(RESULTS, "fig_review5_real_results.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[saved]", path, flush=True)


def physical_figure(analysis):
    entry = analysis["coordinates"]["rfft"]["new_physical_frozen_exponent"]
    raw = load_json("review5_physical_kernels.json")
    with np.load(os.path.join(RESULTS, "review5_physical_kernels_operators.npz")) as kernel_file:
        figure, axes = plt.subplots(2, 4, figsize=(12.2, 6.0))
        output = {"cfg": {"plot": "review5 direct PSF held-out curves", "coordinate": "rfft",
                          "psf_display": "central 21x21 crop; square root of maximum-normalised nonnegative kernel; no density data clipped",
                          "kernel_selection": "measured operator nearest to rFFT u0=.4",
                          "calibration_legend": "R5DO/R5DE use a two-source interpolated anchor; other panels use an exact measured anchor"},
                  "source_sha256": {
                      "review5_physical_analysis.json": sha256(os.path.join(RESULTS, "review5_physical_analysis.json")),
                      "review5_physical_kernels.json": sha256(os.path.join(RESULTS, "review5_physical_kernels.json")),
                      "review5_physical_kernels_operators.npz": sha256(os.path.join(
                          RESULTS, "review5_physical_kernels_operators.npz"))},
                  "pooled": entry["pooled"], "image_bootstrap": entry["image_bootstrap"],
                  "shapes": {}}
        for panel, shape in enumerate(PHYSICAL_SHAPES):
            axis = axes.flat[panel]
            curve = checked_curve(entry["per_shape"][shape])
            operators = [op for op in raw["cfg"]["operators"] if op["shape"] == shape]
            operator = min(operators, key=lambda op: abs(op["u_rfft"] - .4))
            kernel = kernel_file["op%03d_kernel" % operator["op_index"]]
            if kernel.shape != (63, 63) or np.min(kernel) < 0 or abs(kernel.sum() - 1) > 1e-12:
                raise RuntimeError("Invalid stored PSF for " + shape)
            output["shapes"][shape] = {"curve": curve,
                                       "display_operator": {key: operator[key] for key in
                                                            ("op_index", "u_rfft", "u_full", "kernel_sha256")}}
            interpolated = shape in {"R5DO", "R5DE"}
            draw_curve(axis, curve, "%s: %.2f%%" % (shape, 100 * curve["relative_rmse"]),
                       observed_label="Measured image mean",
                       prediction_label="Interpolated anchor (2 sources)" if interpolated
                       else "Exact measured anchor")
            if interpolated:
                axis.legend(frameon=False, loc="lower left", fontsize=7.0)
            inset = axis.inset_axes([.65, .63, .30, .30])
            inset.imshow(np.sqrt(kernel[21:42, 21:42] / kernel.max()),
                         cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_color(MUTED)
                spine.set_linewidth(.6)
            if panel >= 4:
                axis.set_xlabel("Retained rFFT-grid power $u$")
            else:
                axis.set_xlabel("")
            if panel % 4:
                axis.set_ylabel("")
        axes.flat[0].legend(frameon=False, loc="upper left", fontsize=8.6)
        figure.tight_layout(w_pad=1.2, h_pad=1.6)
        save_figure(figure, "fig_review5_physical_results")
    output["script_sha256"] = sha256(__file__)
    path = os.path.join(RESULTS, "fig_review5_physical_results.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[saved]", path, flush=True)


def main():
    real_figure(load_json("review5_real_scaling_analysis.json"))
    physical_figure(load_json("review5_physical_analysis.json"))


if __name__ == "__main__":
    main()
