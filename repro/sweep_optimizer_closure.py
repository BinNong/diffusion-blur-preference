r"""Review-3 closure: larger direct-score optimisation and kernel-bias analysis.

Criteria fixed on 2026-11-17 before running this experiment.
O0: corrected symmetric 15x15 Gaussian theta*=1.5, generated images 0--3 and real BSDS images
    0--3, sigma_n=.172 and .5. Use deterministic cudnn, original observation seeds, no clipping,
    and the declared smoothed-prior objective L=D+q_t with t=sigma_n. No exact-clean-posterior or
    universal over-blur claim is made.
O1: Adam uses all 21 grid points, three starts (y, h_theta*y, and y+0.01 fixed-seed noise),
    1200 steps, lr=.003 with cosine decay to 5%, and batches of at most four. Retain the lowest
    final L at each theta without using truth for selection. Save all run metrics and the selected
    final images, not just a direction count. No global certificate or required convergence sign.
O2: L-BFGS is a separate selected-point arm at theta={0,1.5,2.5}, sigma_n=.5, starts y/h_theta*y,
    max_iter=60,max_eval=75, strong_wolfe, tolerance_grad=1e-8,tolerance_change=1e-12. Each actual
    q evaluation uses the ODE and one probe shared across all calls within an image/noise profile.
    It is not compared as a full-grid winner against the different Adam budget.
O3: save objective history, actual score gradient RMS, last-50 Adam drift, start-to-start spread,
    endpoint pixels, q/data terms and source probe hashes. Check one ODE directional derivative at
    theta=0 as a diagnostic, not a global gradient certificate.
O4: for each Adam profile, also measure clean Lambda=q_t(x_star)-q_t(h_theta* x_star). Report
    selected kernel bias and its Spearman association with clean Lambda, using whole-image cluster
    resampling. Do not infer causality or universal posterior preference. L-BFGS remains a local
    selected-point optimisation check; no restoration-quality claim is inferred.
O5: resume requires exact config/script match and complete records. Smoke is 20 Adam steps or two
    L-BFGS iterations on one image, and is not a scientific result.

Run: ./venv2/bin/python repro/sweep_optimizer_closure.py --mode adam --out optimizer_adam.json
     ./venv2/bin/python repro/sweep_optimizer_closure.py --mode lbfgs --out optimizer_lbfgs.json
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from edm import load_local_model
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn
from sweep_overblur_generalization import Blur

GRID = [round(0.125 * index, 4) for index in range(21)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("adam", "lbfgs"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", choices=("generated", "real", "both"), default="both")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.out = "smoke_" + os.path.basename(args.out)
    output = os.path.join(PROJ, "results", args.out)
    sources = ("generated", "real") if args.source == "both" else (args.source,)
    if args.smoke:
        sources = sources[:1]
        args.indices = args.indices[:1]
    noises = [0.5] if args.mode == "lbfgs" or args.smoke else [0.172, 0.5]
    grid = [0.0, 1.5, 2.5] if args.mode == "lbfgs" or args.smoke else GRID
    starts = ["y", "blur"] if args.mode == "lbfgs" else ["y", "blur", "perturbed"]
    cfg = {"mode": args.mode, "sources": sources, "indices": args.indices, "noises": noises,
           "theta_star": 1.5, "grid": grid, "starts": starts,
           "optimizer": args.mode, "steps": 2 if args.smoke and args.mode == "lbfgs"
           else (20 if args.smoke else (60 if args.mode == "lbfgs" else 1200)),
           "max_eval": 3 if args.smoke and args.mode == "lbfgs" else 75,
           "learning_rate": 0.003 if args.mode == "adam" else 0.5,
           "final_learning_rate_fraction": 0.05,
           "batch_size": 1 if args.mode == "lbfgs" else 4,
           "line_search": "strong_wolfe" if args.mode == "lbfgs" else None,
           "tolerance_grad": 1e-8 if args.mode == "lbfgs" else None,
           "tolerance_change": 1e-12 if args.mode == "lbfgs" else None,
           "unconstrained": True, "cudnn_deterministic": True, "cudnn_benchmark": False,
           "preregistered": "2026-11-17", "smoke": args.smoke, "criteria": __doc__,
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("O5 existing config/script mismatch")
    else:
        result = {"cfg": cfg, "records": []}

    image_output = output.replace(".json", "_x.pt")
    if result["records"] and not os.path.exists(image_output):
        raise RuntimeError("O5 saved records lack endpoint tensors")
    tensors = (torch.load(image_output, map_location="cpu")
               if os.path.exists(image_output) else [])
    if len(tensors) != len(result["records"]):
        raise RuntimeError("O5 tensor/record count mismatch")

    def save():
        for record in result["records"]:
            if "probe" in record:
                tensors.append({"source": record["source"], "img": record["img"],
                                "noise": record["noise"], "probe": record.pop("probe"),
                                "selected_images": record.pop("selected_images")})
        if len(tensors) != len(result["records"]):
            raise RuntimeError("O5 tensor/record count mismatch")
        torch.save(tensors, image_output)
        with open(output, "w") as handle:
            json.dump(result, handle, indent=1)

    blur = Blur("gaussian")
    kernel = blur.kernel(1.5)
    if float((kernel[0, 0] - kernel[0, 0].flip(0).flip(1)).abs().max()) > 1e-6:
        raise RuntimeError("O0 asymmetric kernel")
    if abs(float(kernel.sum()) - 1.0) > 1e-6:
        raise RuntimeError("O0 kernel normalisation")
    torch.manual_seed(20261117)
    torch.cuda.manual_seed(20261117)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_local_model("edm-ffhq-64x64-uncond-vp.pkl").cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
    ode_flow, _ = get_ode_flow(prior)
    original_randint = torch.randint_like
    start_time = time.time()

    for source in sources:
        path = ("/tmp/pool_ffhq64_256_s0.pt" if source == "generated"
                else os.path.join(PROJ, "data", "bsds300_real_test_64.pt"))
        images = torch.load(path, map_location="cpu")
        for index in args.indices:
            sharp = images[index:index + 1].cuda().float()
            clean = blur.A(sharp, 1.5)
            for noise in noises:
                if any(row["source"] == source and row["img"] == index and row["noise"] == noise
                       for row in result["records"]):
                    continue
                seed = (1000 * index if source == "generated" else 20261111 + 1000 * index)
                seed += int(noise * 100000)
                generator = torch.Generator(device="cuda").manual_seed(seed)
                observation = clean + noise * torch.randn(clean.shape, generator=generator,
                                                           device="cuda")
                epsilon = torch.randint_like(sharp, low=0, high=2).float() * 2.0 - 1.0
                probe_hash = hashlib.sha256(epsilon.detach().cpu().numpy().tobytes()).hexdigest()

                def fixed_probe(tensor, low=0, high=2):
                    return ((epsilon + 1.0) / 2.0).to(tensor.dtype)

                @torch.no_grad()
                def q_value(image):
                    torch.randint_like = fixed_probe
                    try:
                        return float(likelihood_fn(image, ode_flow, t_spans=[80.0, float(noise)],
                                                   rtol=1e-5, atol=1e-5, method="RK45").item())
                    finally:
                        torch.randint_like = original_randint

                @torch.no_grad()
                def score_values(image, theta):
                    residual = blur.A(image, theta) - observation
                    data = float(residual.square().sum() / (2.0 * noise ** 2))
                    denoised = model(image, noise)
                    gradient = (blur.AT(residual, theta) + image - denoised) / noise ** 2
                    return data, gradient

                clean_lambda = q_value(sharp) - q_value(clean)
                runs = [(theta, start) for theta in grid for start in starts]
                profile = []
                selected_tensors = []
                for offset in range(0, len(runs), cfg["batch_size"]):
                    chunk = runs[offset:offset + cfg["batch_size"]]
                    initial = []
                    for theta, start_name in chunk:
                        if start_name == "y":
                            initial.append(observation)
                        elif start_name == "blur":
                            initial.append(blur.A(observation, theta))
                        else:
                            initial.append(observation + 0.01 * torch.randn(
                                observation.shape, generator=generator, device="cuda"))
                    initial = torch.cat(initial, dim=0)
                    image = torch.nn.Parameter(initial.clone())
                    initial_metrics = []
                    for position, (theta, start_name) in enumerate(chunk):
                        data, gradient = score_values(image[position:position + 1].detach(), theta)
                        q_initial = q_value(image[position:position + 1].detach())
                        initial_metrics.append((data, q_initial,
                                                float(gradient.square().mean().sqrt())))
                    if args.mode == "adam":
                        optimizer = torch.optim.Adam([image], lr=cfg["learning_rate"])
                        history_step = max(0, cfg["steps"] - 51)
                        previous = None
                        for step in range(cfg["steps"]):
                            fraction = 0.5 * (1.0 + math.cos(math.pi * step / max(cfg["steps"] - 1, 1)))
                            lr = cfg["learning_rate"] * (0.05 + 0.95 * fraction)
                            for group in optimizer.param_groups:
                                group["lr"] = lr
                            gradients = []
                            for position, (theta, _) in enumerate(chunk):
                                _, gradient = score_values(image[position:position + 1].detach(), theta)
                                gradients.append(gradient)
                            image.grad = torch.cat(gradients, dim=0)
                            optimizer.step()
                            if step == history_step:
                                previous = image.detach().clone()
                            if not torch.isfinite(image).all():
                                raise RuntimeError("O1 non-finite Adam iterate")
                        state = {}
                    else:
                        if len(chunk) != 1:
                            raise RuntimeError("O2 requires one independent L-BFGS run per call")
                        history = []
                        optimizer = torch.optim.LBFGS([image], lr=cfg["learning_rate"],
                            max_iter=cfg["steps"], max_eval=cfg["max_eval"], history_size=50,
                            tolerance_grad=cfg["tolerance_grad"],
                            tolerance_change=cfg["tolerance_change"], line_search_fn="strong_wolfe")

                        def closure():
                            data, gradient = score_values(image.detach(), chunk[0][0])
                            q = q_value(image.detach())
                            loss = data + q
                            history.append(float(loss))
                            image.grad = gradient
                            if not math.isfinite(loss) or not torch.isfinite(gradient).all():
                                raise RuntimeError("O2 non-finite L-BFGS evaluation")
                            return torch.tensor(loss, device=image.device, dtype=image.dtype)

                        optimizer.step(closure)
                        previous = image.detach().clone()
                        state = {"n_iter": optimizer.state[image]["n_iter"],
                                 "n_eval": optimizer.state[image]["func_evals"],
                                 "history": history}
                    for position, (theta, start_name) in enumerate(chunk):
                        final = image[position:position + 1].detach()
                        data, gradient = score_values(final, theta)
                        q_final = q_value(final)
                        data_initial, q_initial, gradient_initial = initial_metrics[position]
                        drift = float((final - previous[position:position + 1]).square().mean().sqrt())
                        row = {"theta": theta, "start": start_name, "data": data, "q": q_final,
                               "L": data + q_final, "data_initial": data_initial,
                               "q_initial": q_initial, "L_initial": data_initial + q_initial,
                               "L_final_minus_initial": data + q_final - data_initial - q_initial,
                               "gradient_rms_final": float(gradient.square().mean().sqrt()),
                               "gradient_rms_initial": gradient_initial,
                               "image_drift_rms_last50": drift if args.mode == "adam" else None,
                               "max_abs_pixel": float(final.abs().max()), **state}
                        profile.append(row)
                        selected_tensors.append(final.cpu())
                    print("[O1/O2]", args.mode, source, index, noise, offset, "/", len(runs),
                          "elapsed", round(time.time() - start_time), flush=True)
                    del image, optimizer
                    torch.cuda.empty_cache()
                selected = {}
                for theta in grid:
                    candidates = [row for row in profile if row["theta"] == theta]
                    selected[theta] = min(candidates, key=lambda row: row["L"])
                best = min(selected.values(), key=lambda row: row["L"])
                chosen_images = []
                for theta in grid:
                    start_name = selected[theta]["start"]
                    chosen_images.append(selected_tensors[runs.index((theta, start_name))])
                check_image = selected_tensors[0].cuda()
                _, gradient = score_values(check_image, 0.0)
                direction = -gradient / gradient.norm().clamp_min(1e-30)
                displacement = 0.003 * math.sqrt(direction.numel()) * direction
                q_plus = q_value(check_image + displacement)
                q_minus = q_value(check_image - displacement)
                data_plus = float(((blur.A(check_image + displacement, 0.0) - observation)
                                   .square().sum() / (2.0 * noise ** 2)))
                data_minus = float(((blur.A(check_image - displacement, 0.0) - observation)
                                    .square().sum() / (2.0 * noise ** 2)))
                predicted = float((gradient * direction).sum() * math.sqrt(direction.numel()))
                measured = (q_plus + data_plus - q_minus - data_minus) / (2.0 * 0.003)
                check = {"theta": 0.0, "start": "y", "perturbation_rms": 0.003,
                         "score_predicted_derivative_per_rms": predicted,
                         "ode_central_difference_per_rms": measured,
                         "difference": measured - predicted}
                record = {"source": source, "img": index, "noise": noise,
                          "observation_seed": seed, "probe_sha256": probe_hash,
                          "clean_lambda": clean_lambda, "runs": profile,
                          "profile": list(selected.values()), "argmin_theta": best["theta"],
                          "directional_gradient_check": check,
                          "selected_images": chosen_images, "probe": epsilon.cpu()}
                result["records"].append(record)
                save()
                print("[profile]", args.mode, source, index, noise, "argmin", best["theta"],
                      "elapsed", round(time.time() - start_time), flush=True)
                del observation
                torch.cuda.empty_cache()
            del sharp, clean
    expected = len(sources) * len(args.indices) * len(noises)
    if len(result["records"]) != expected:
        raise RuntimeError("O5 incomplete profile set")
    result["complete"] = True
    save()
    print("[saved]", output, "records", len(result["records"]), "elapsed",
          round(time.time() - start_time), flush=True)


if __name__ == "__main__":
    main()
