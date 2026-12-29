"""Independent CPU guards for frozen review-5 operators; no density measurements."""
import hashlib
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import SMOOTH, physical_curves
from review5_operators import base_operators, coordinates, tuned_physical_operators


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    frozen = json.load(open(os.path.join(RESULTS, "review5_protocol_frozen.json")))
    for path in ("repro/sweep_review5_scaling.py", "repro/review5_operators.py"):
        if sha256(os.path.join(PROJ, path)) != frozen["files_sha256"][path]:
            raise RuntimeError("Frozen operator source changed: " + path)
    base = base_operators()
    physical = tuned_physical_operators()
    if len(base) != 66 or len(physical) != 48:
        raise RuntimeError("Wrong operator count")
    old = physical_curves()
    for key in SMOOTH:
        shape = "%s/%g" % key
        expected = np.sort(old[key][0])
        actual = np.sort([record["u_rfft"] for record, _ in base if record["shape"] == shape])
        if len(actual) != 6 or np.max(np.abs(expected - actual)) > 1e-12:
            raise RuntimeError("Original physical path mismatch: " + shape)
    for filename, shape in (("review4_final_test.json", "R4C"),
                            ("review4_final_test.json", "R4E"),
                            ("review4_final_test.json", "R4G"),
                            ("review4_final_test.json", "R4S")):
        raw = json.load(open(os.path.join(RESULTS, filename)))
        expected = sorted(1 - row["kunif"] for row in raw["rows"] if row["meta"]["fid"] == shape)
        actual = sorted(record["u_rfft"] for record, _ in base if record["shape"] == shape)
        if np.max(np.abs(np.asarray(expected) - actual)) > 1e-12:
            raise RuntimeError("R4 path mismatch: " + shape)
    max_base_norm = 0.0
    for record, arrays in base:
        power = arrays["power"]
        if not np.isfinite(power).all() or power.min() < -1e-12 or power.max() > 1 + 1e-12:
            raise RuntimeError("Zero-phase power guard failed")
        if abs(power[0, 0] - 1) > 1e-12:
            raise RuntimeError("Zero-phase DC guard failed")
        rfft_u, full_u = coordinates(power)
        if abs(rfft_u - record["u_rfft"]) > 1e-12 or abs(full_u - record["u_full"]) > 1e-12:
            raise RuntimeError("Stored coordinate mismatch")
        max_base_norm = max(max_base_norm, float(np.sqrt(power.max())))
    rng = np.random.default_rng(20261224)
    image = rng.normal(size=(64, 64))
    sample_points = [(0, 0), (1, 7), (31, 31), (32, 32), (63, 63), (12, 50)]
    rows = []
    for record, arrays in physical:
        kernel = arrays["kernel"]
        if kernel.shape != (63, 63) or not np.isfinite(kernel).all() or kernel.min() < 0:
            raise RuntimeError("Direct PSF samples invalid")
        if abs(float(kernel.sum()) - 1) > 1e-12:
            raise RuntimeError("Direct PSF normalisation failed")
        padded = np.zeros((64, 64), dtype=np.float64)
        padded[:63, :63] = kernel
        response = np.fft.fft2(padded)
        if abs(response[0, 0] - 1) > 1e-12 or np.max(np.abs(response)) > 1 + 1e-12:
            raise RuntimeError("Direct PSF DC/operator-norm guard failed")
        if np.max(np.abs(np.fft.ifft2(response).real - padded)) > 1e-12:
            raise RuntimeError("Complex-response round trip failed")
        u_rfft, u_full = coordinates(np.abs(np.fft.rfft2(padded)) ** 2)
        if abs(u_rfft - record["u_rfft"]) > 1e-12 or abs(u_full - record["u_full"]) > 1e-12:
            raise RuntimeError("Direct PSF coordinate mismatch")
        if abs(u_full - float(np.mean(np.abs(response) ** 2))) > 1e-12:
            raise RuntimeError("Full-grid mean mismatch")
        filtered = np.fft.ifft2(np.fft.fft2(image) * response).real
        direct = []
        for i, j in sample_points:
            value = 0.0
            for a in range(63):
                for b in range(63):
                    value += kernel[a, b] * image[(i - a) % 64, (j - b) % 64]
            direct.append(value)
        circular_error = float(np.max(np.abs(filtered[[p[0] for p in sample_points],
                                                       [p[1] for p in sample_points]] - direct)))
        if circular_error > 1e-9:
            raise RuntimeError("Circular spatial/FFT convolution mismatch")
        rows.append({"id": record["id"], "shape": record["shape"],
                     "u_rfft": u_rfft, "u_full": u_full,
                     "target_absolute_error": record["target_absolute_error"],
                     "kernel_sum": float(kernel.sum()), "kernel_min": float(kernel.min()),
                     "dc_response": float(response[0, 0].real),
                     "max_transfer_magnitude": float(np.max(np.abs(response))),
                     "circular_convolution_max_error": circular_error,
                     "kernel_sha256": record["kernel_sha256"]})
    output = {"cfg": {"script_sha256": sha256(__file__),
                      "frozen_sources_verified": True, "cpu_only": True},
              "original_seven_reference_paths_match": True,
              "r4_paths_match": True, "max_zero_phase_transfer_magnitude": max_base_norm,
              "direct_psf_count": len(rows), "direct_psf_rows": rows,
              "max_target_absolute_error": max(row["target_absolute_error"] for row in rows),
              "max_circular_convolution_error": max(row["circular_convolution_max_error"] for row in rows),
              "source_sha256": {path: sha256(os.path.join(PROJ, path))
                                for path in ("repro/review5_operators.py",
                                             "repro/sweep_review5_scaling.py")}}
    destination = os.path.join(RESULTS, "review5_operator_validation.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[saved]", destination, "PSFs", len(rows),
          "max target error", output["max_target_absolute_error"],
          "max circular error", output["max_circular_convolution_error"], flush=True)


if __name__ == "__main__":
    main()
