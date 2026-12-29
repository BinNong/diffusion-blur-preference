r"""Review-3 closure: full-curve ODE solver and trace-estimator validation.

Criteria fixed on 2026-11-17 before running this sweep. No existing raw file is overwritten.
N0: use generated-pool images 0:4, the same 20 W2/W8/TK50 operators as the N=120 law, and
    t=.002. Reconstruct spectra with the validated full_coordinate implementation. Use cudnn
    deterministic=True/benchmark=False for this entire new protocol. Every method in a paired
    comparison uses the same stored probe vectors, not merely the same RNG seed name.
N1: with Rademacher probe 0, evaluate RK45 rtol=atol=1e-5 and 1e-6, DOP853 1e-5, and geometric
    fixed-step RK4 at 512 steps. fixed_step_validation.json must have pass=True before any
    scientific case. Each case evaluates q_sharp once and all 20 operators for all four images.

Cost amendment on 2026-11-18 before the full curve: the one-image/three-operator smoke used
DOP853 1e-6, taking about 392 s per blurred evaluation. benchmark_ode_solver_cost.py measured
DOP853 1e-5 at about 80 s per evaluation, with Lambda 858.125 versus 858.3046875 at the strict
point (difference -0.1796875 nats). The full DOP853 curve therefore uses 1e-5. The strict
1e-6 smoke comparison remains three points on one image, not a full-curve guarantee. No full
scientific curve was visible when this computational-budget choice was made.
N2: evaluate 32 independent Rademacher replicates with default RK45 1e-5. Within a replicate,
    share its probe across sharp and all blurred inputs. Aggregate prefixes K=1,4,16,32 by
    averaging q, and propagate Lambda and direct fitted parameters. Do not call K a confidence
    interval over images or claim all numerical uncertainty is jointly sampled.
N3: evaluate eight independent Gaussian probes with default RK45, retaining the same curve
    protocol. Compare estimator families as finite-sample numerical variability, not a proof
    that a particular estimator is exact. Save every q value and verbatim probe vector.
N4: per-case resume requires complete config and script SHA-256 equality. A partial case is
    discarded and restarted as a whole; no partial curves are silently accepted. Smoke uses one
    image, W2, three operators, and steps=64, never for scientific conclusions.

Run: ./venv2/bin/python repro/sweep_ode_closure.py --out ode_closure.json
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review2 import full_coordinate
from edm import load_local_model
from edm.prior import ScorePrior, get_ode_flow, likelihood_fn
from fixed_step_likelihood import likelihood_fixed_step
from sweep_law_stability import operators as law_operators


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="ode_closure.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.out = "smoke_" + os.path.basename(args.out)
    with open(os.path.join(PROJ, "results", "fixed_step_validation.json")) as handle:
        validation = json.load(handle)
    if not validation.get("pass"):
        raise RuntimeError("N1 requires the fixed-step analytic guard to pass")
    all_operators = law_operators()
    families = ("W2", "W8", "TK50")
    n_images = 1 if args.smoke else 4
    if args.smoke:
        all_operators = {"W2": all_operators["W2"][:3]}
    cases = []
    if args.smoke:
        cases = [("rk45", 1e-5, None, 0, "rademacher"),
                 ("dop853", 1e-6, None, 0, "rademacher"),
                 ("rk4", None, 64, 0, "rademacher"),
                 ("rk45", 1e-5, None, 0, "gaussian")]
    else:
        for solver, tolerance in (("rk45", 1e-5), ("rk45", 1e-6), ("dop853", 1e-5)):
            cases.append((solver, tolerance, None, 0, "rademacher"))
        cases.append(("rk4", None, 512, 0, "rademacher"))
        cases.extend(("rk45", 1e-5, None, repeat, "rademacher") for repeat in range(1, 32))
        cases.extend(("rk45", 1e-5, None, repeat, "gaussian") for repeat in range(8))
    cfg = {"images": list(range(n_images)), "t": 0.002, "families": list(all_operators),
           "operators_per_family": len(next(iter(all_operators.values()))),
           "cases": [{"solver": a, "rtol": b, "steps": c, "repeat": d, "trace": e}
                     for a, b, c, d, e in cases],
           "trace_seed": 20261113, "cudnn_deterministic": True, "cudnn_benchmark": False,
           "smoke": args.smoke, "criteria": __doc__,
           "fixed_step_validation_sha256": hashlib.sha256(open(os.path.join(
               PROJ, "results", "fixed_step_validation.json"), "rb").read()).hexdigest(),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    output = os.path.join(PROJ, "results", args.out)
    if os.path.exists(output):
        with open(output) as handle:
            result = json.load(handle)
        if result["cfg"] != cfg:
            raise RuntimeError("N4 existing output config/script mismatch")
    else:
        result = {"cfg": cfg, "trace_vectors": [], "rows": []}

    def save():
        with open(output, "w") as handle:
            json.dump(result, handle, indent=1)

    torch.manual_seed(cfg["trace_seed"])
    torch.cuda.manual_seed(cfg["trace_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = load_local_model("edm-ffhq-64x64-uncond-vp.pkl").cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prior = ScorePrior(denoiser=lambda x, t, *a, **k: model(x, t, *a, **k))
    ode_flow, _ = get_ode_flow(prior)
    images = torch.load("/tmp/pool_ffhq64_256_s0.pt", map_location="cuda")[:n_images].float()
    vectors = []
    for trace in ("rademacher", "gaussian"):
        count = 1 if args.smoke else (32 if trace == "rademacher" else 8)
        if trace == "rademacher":
            values = [torch.randint_like(images, low=0, high=2).float() * 2.0 - 1.0
                      for _ in range(count)]
        else:
            values = [torch.randn_like(images) for _ in range(count)]
        vectors.extend((trace, repeat, value) for repeat, value in enumerate(values))
    encoded = [{"trace": trace, "repeat": repeat,
                "sha256": hashlib.sha256(vector.detach().cpu().numpy().tobytes()).hexdigest()}
               for trace, repeat, vector in vectors]
    if result["trace_vectors"] and result["trace_vectors"] != encoded:
        raise RuntimeError("N4 stored probe mismatch")
    result["trace_vectors"] = encoded
    probe_output = output.replace(".json", "_probes.pt")
    torch.save({"%s:%d" % (trace, repeat): vector.detach().cpu()
                for trace, repeat, vector in vectors}, probe_output)
    result["probe_file_sha256"] = hashlib.sha256(open(probe_output, "rb").read()).hexdigest()
    save()
    original_randint = torch.randint_like
    original_randn = torch.randn_like
    start_time = time.time()
    for solver, tolerance, steps, repeat, trace in cases:
        case_id = "%s_probe%d" % (solver if solver != "rk4" else "rk4_512", repeat)
        if trace == "gaussian":
            case_id += "_gaussian"
        if solver != "rk4":
            case_id += "_tol%g" % tolerance
        existing = [row for row in result["rows"] if row["case_id"] == case_id]
        if existing and len(existing[0]["operators"]) == len(next(iter(all_operators.values()))):
            continue
        if existing:
            print("[N4 restart partial case]", case_id, flush=True)
        result["rows"] = [row for row in result["rows"] if row["case_id"] != case_id]
        epsilon = next(vector for tr, rep, vector in vectors if tr == trace and rep == repeat)

        @torch.no_grad()
        def q_values(image):
            if solver == "rk4":
                return [float(value) for value in likelihood_fixed_step(
                    image, ode_flow, [80.0, cfg["t"]], steps, epsilon).reshape(-1)]
            if trace == "rademacher":
                def fixed_probe(tensor, low=0, high=2):
                    return ((epsilon + 1.0) / 2.0).to(tensor.dtype)
                torch.randint_like = fixed_probe
            else:
                def fixed_probe(*shape, dtype=None, layout=None, device=None, requires_grad=False):
                    return epsilon.to(dtype=dtype, device=device)
                torch.randn_like = fixed_probe
            try:
                values = likelihood_fn(image, ode_flow, t_spans=[80.0, cfg["t"]],
                                       rtol=tolerance, atol=tolerance, method=solver.upper(),
                                       hutchinson_type=trace)
                return [float(value) for value in values.reshape(-1)]
            finally:
                torch.randint_like = original_randint
                torch.randn_like = original_randn

        row = {"case_id": case_id, "solver": solver, "rtol": tolerance, "steps": steps,
               "repeat": repeat, "trace": trace, "q_sharp": q_values(images), "families": {}}
        result["rows"].append(row)
        save()
        for family, family_operators in all_operators.items():
            operator_rows = []
            for u, power in family_operators:
                gate = torch.from_numpy(power).cuda()[None, None]
                blurred = torch.fft.irfft2(torch.fft.rfft2(images.double(), dim=(-2, -1))
                                           * gate.sqrt(), s=(64, 64), dim=(-2, -1)).float()
                q_blur = q_values(blurred)
                lambdas = [sharp - blur for sharp, blur in zip(row["q_sharp"], q_blur)]
                operator_rows.append({"u_rfft": u, "q_blur": q_blur, "lambda": lambdas})
                row["families"][family] = operator_rows
                save()
                print("[N1/N2/N3]", case_id, family, len(operator_rows), "/",
                      len(family_operators), "elapsed", round(time.time() - start_time), flush=True)
                del blurred, gate
                torch.cuda.empty_cache()
    result["complete"] = True
    save()
    print("[saved]", output, "cases", len(result["rows"]), "elapsed",
          round(time.time() - start_time), flush=True)


if __name__ == "__main__":
    main()
