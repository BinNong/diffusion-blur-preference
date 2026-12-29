"""Plot stored review-3 scaling analysis; no model evaluation or bootstrap recomputation."""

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
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
MUTED, INK = "#5f6368", "#202124"
COLOURS = {"W1": GREEN, "W4": "#c2185b", "B1": "#00838f", "M2": "#6d4c41"}
plt.rcParams.update({"font.size": 12.5, "axes.labelsize": 12.3, "axes.titlesize": 13.0,
                     "legend.fontsize": 10.2, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "axes.grid": True,
                     "grid.color": "#e8eaed", "grid.linewidth": 0.5, "figure.dpi": 200,
                     "savefig.dpi": 240, "axes.spines.top": False, "axes.spines.right": False})


def main():
    with open(os.path.join(RESULTS, "fig_law.json")) as handle:
        old = json.load(handle)
    with open(os.path.join(RESULTS, "review3_scaling_law.json")) as handle:
        analysis = json.load(handle)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.35))
    ax = axes[0]
    collapse = old["collapse"]
    u = np.asarray(collapse["u"])
    ax.fill_between(u, collapse["band_lo"], collapse["band_hi"], color=BLUE, alpha=0.20,
                    lw=0, label="7 reference smooth blurs")
    ax.axhline(1.0, color=BLUE, lw=1.5)
    for key, colour in COLOURS.items():
        curve = collapse["new"][key]
        ax.plot(curve["u"], curve["C"], "-o", color=colour, lw=1.15, ms=2.0, label=key)
    ax.plot(collapse["ideal"]["u"], collapse["ideal"]["C"], "--", color=ORANGE,
            lw=1.4, label="Hard cut")
    ax.set(xscale="log", xlim=(0.115, 0.75), ylim=(0.56, 1.22),
           xlabel=r"Retained rFFT-grid power $u$",
           ylabel=r"Frozen-exponent $C(u)$ / reference mean")
    ax.set_xticks([0.12, 0.2, 0.35, 0.5, 0.7])
    ax.set_xticklabels(["0.12", "0.2", "0.35", "0.5", "0.7"])
    ax.minorticks_off()
    ax.set_title("(a) Shape residual at fixed $u$", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.3,
              columnspacing=0.7, borderaxespad=0.1)

    ax = axes[1]
    segments = old["segments"]
    ax.fill_between([0.15, 0.65], [-0.95, -1.62], [-0.65, -1.50], color=BLUE,
                    alpha=0.0, lw=0)
    for segment in segments:
        lo, hi = sorted([segment["u_lo"], segment["u_hi"]])
        ax.fill_between([lo, hi], segment["b_min"], segment["b_max"], color=BLUE,
                        alpha=0.20, lw=0)
        mid = segment["u_mid"]
        ax.plot([lo, hi], [segment["b_mean"]] * 2, color=BLUE, lw=1.5)
        for key, colour in COLOURS.items():
            ax.plot(mid, segment["b_new"][key], "o", color=colour, ms=3.4)
    ax.plot([], [], color=BLUE, lw=1.5, label="Reference segment mean/band")
    ax.plot([], [], "o", color=MUTED, ms=3.4, label="Validation-shape estimates")
    parameters = analysis["direct_candidate_fits"]["one_power"]["parameters"]
    grid = np.geomspace(0.135, 0.68, 180)
    exponent = parameters["b_inf"] + parameters["A"] * grid ** parameters["q"]
    ax.plot(grid, exponent, color=INK, lw=1.6,
            label="Direct integrated fit (dense curves)")
    ax.set(xscale="log", xlim=(0.135, 0.68), ylim=(-2.8, -0.45),
           xlabel="$u$ (segment midpoint for markers)",
           ylabel=r"$b(u)=\mathrm{d}\log\bar\Lambda/\mathrm{d}\log u$")
    ax.set_xticks([0.15, 0.2, 0.35, 0.5, 0.65])
    ax.set_xticklabels(["0.15", "0.2", "0.35", "0.5", "0.65"])
    ax.minorticks_off()
    ax.set_title("(b) Shared exponent, then integrate", loc="left")
    ax.legend(frameon=False, loc="lower left", ncol=1, handlelength=1.3,
              borderaxespad=0.1)

    ax = axes[2]
    external = analysis["generalisation"]["one_power"]["external"]
    for key, colour in COLOURS.items():
        row = external[key]
        ax.plot(row["u"], 100.0 * (np.asarray(row["predicted"]) / row["observed"] - 1.0),
                "-o", color=colour, lw=1.2, ms=3.0, label=key)
    boundary = external["lowpass/0.25"]
    ax.plot(boundary["u"], 100.0 * (np.asarray(boundary["predicted"])
                                   / boundary["observed"] - 1.0),
            "--s", color=ORANGE, lw=1.2, ms=2.8, label="Hard-cut boundary")
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.axvline(0.4, color=MUTED, lw=0.8, ls=":", label="$u_0=0.4$")
    errors = [100.0 * (np.asarray(row["predicted"]) / row["observed"] - 1.0)
              for row in external.values()]
    y_low = float(np.floor(min(np.min(error) for error in errors) - 0.5))
    y_high = float(np.ceil(max(np.max(error) for error in errors) + 0.5))
    ax.set(xscale="log", xlim=(0.135, 0.75), ylim=(y_low, y_high),
           xlabel="Retained rFFT-grid power $u$", ylabel="Prediction error (%)")
    ax.set_xticks([0.15, 0.2, 0.35, 0.5, 0.7])
    ax.set_xticklabels(["0.15", "0.2", "0.35", "0.5", "0.7"])
    ax.minorticks_off()
    ax.set_title("(c) Calibrate once, predict the rest", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.2,
              columnspacing=0.6, borderaxespad=0.1)
    fig.tight_layout(w_pad=1.15)
    os.makedirs(PAPER, exist_ok=True)
    for extension in ("pdf", "png"):
        path = os.path.join(PAPER, "fig_scaling_law." + extension)
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print("[saved]", path)
    plt.close(fig)
    candidate_summary = {}
    for model, fit in analysis["direct_candidate_fits"].items():
        candidate_summary[model] = {
            "parameters": fit["parameters"], "log_rmse": fit["log_rmse"],
            "aic": fit["aic"], "aicc": fit["aicc"], "bic": fit["bic"],
            "k_including_variance": fit["k_including_variance"],
            "pooled": analysis["generalisation"][model]["pooled"]}
    output = {"cfg": {"plot": "review3 scaling law", "source": "stored JSON only",
                      "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
              "panel_a": collapse, "panel_b_segments": segments,
              "direct_exponent": parameters,
              "panel_c_external_predictions": external,
              "candidate_summary": candidate_summary}
    path = os.path.join(RESULTS, "fig_scaling_law.json")
    with open(path, "w") as handle:
        json.dump(output, handle, indent=1)
    print("[saved]", path)


if __name__ == "__main__":
    main()
