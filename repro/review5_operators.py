r"""Operator constructions for the review-5 scaling experiments, fixed 2026-12-24.

The real-image suite uses the seven smooth physical zero-phase references and the four
previously frozen R4 shapes. The separate generated-image stress suite uses eight direct
spatial PSFs: isotropic/anisotropic Moffat, anisotropic Gaussian, circular/elliptical defocus,
horizontal/diagonal motion, and a sampled Airy intensity PSF. A physical path changes its
spatial scale toward the six rFFT targets [.08,.15,.356,.4,.65,.724]. The actual attained
coordinates are retained; discretised defocus can jump across a target, so its calibration uses
log-log interpolation rather than claiming an exact u=.4 sample. These are
new stress operators, not a claim of eight independently preregistered discoveries or of
unseen kernel categories in every case. Every direct PSF is real, nonnegative and sum-normalised
before zero-padding to 64x64. Full FFT multiplication implements circular convolution and
retains the PSF phase; it is not replaced by sqrt(|H|^2).
"""
import hashlib
import os
import sys

import numpy as np
import torch
from scipy.special import j1

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from analyze_review3_law import SMOOTH
from hunt_descriptor import real_g2
from sweep_law_test import halfplane, make_profile, tune_rc

R4 = [("R4C", "r4_cosine", 3.0), ("R4E", "r4_exprat", 1.0),
      ("R4G", "r4_gompertz", 1.0), ("R4S", "r4_smoothstep", 1.0)]
PHYSICAL = [
    ("R5MO", "moffat", {"alpha": 2.5}, "Moffat"),
    ("R5MA", "moffat_anisotropic", {"alpha": 3.5, "ratio": 2.0, "angle": np.pi / 6}, "Moffat"),
    ("R5GA", "gaussian_anisotropic", {"ratio": 3.0, "angle": np.pi / 4}, "Gaussian"),
    ("R5DO", "defocus_disk", {}, "defocus"),
    ("R5DE", "defocus_ellipse", {"ratio": 2.0, "angle": np.pi / 6}, "defocus"),
    ("R5ML", "motion", {"angle": 0.0}, "motion"),
    ("R5MD", "motion", {"angle": np.pi / 4}, "motion"),
    ("R5AO", "airy", {}, "Airy"),
]
TARGET_U = [.08, .15, .356, .4, .65, .724]


def sha256_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def coordinates(power):
    power = np.asarray(power, dtype=np.float64)
    if power.shape != (64, 33):
        raise RuntimeError("Expected a 64x33 rFFT power grid")
    weights = np.full((1, 33), 2.0)
    weights[0, (0, 32)] = 1.0
    u_full = float((weights * power).sum() / (64 * weights.sum()))
    completed = np.concatenate((power, power[:, -2:0:-1]), axis=1)
    if abs(float(completed.mean()) - u_full) > 1e-12:
        raise RuntimeError("Conjugate-completion guard failed")
    return float(power.mean()), u_full


def operator_record(name, shape, category, construction, power=None, kernel=None, **metadata):
    if power is not None:
        u_rfft, u_full = coordinates(power)
        spectral_hash = sha256_array(power)
        kernel_hash = None
    else:
        padded = np.zeros((64, 64), dtype=np.float64)
        padded[:kernel.shape[0], :kernel.shape[1]] = kernel
        response = np.fft.fft2(padded)
        power = np.abs(np.fft.rfft2(padded)) ** 2
        u_rfft, u_full = coordinates(power)
        if abs(u_full - float(np.mean(np.abs(response) ** 2))) > 1e-12:
            raise RuntimeError("Full-FFT coordinate mismatch")
        spectral_hash = sha256_array(power)
        kernel_hash = sha256_array(kernel)
    record = {"id": name, "shape": shape, "category": category,
              "construction": construction, "u_rfft": u_rfft, "u_full": u_full,
              "power_sha256": spectral_hash, "kernel_sha256": kernel_hash,
              **metadata}
    arrays = {"power": power} if kernel is None else {"kernel": kernel}
    return record, arrays


def base_operators():
    operators = []
    for family, theta in SMOOTH:
        reference = real_g2(family, theta)
        kref = 1.0 - float(reference.mean())
        shape = "%s/%g" % (family, theta)
        for index, beta in enumerate([.35 / kref, .60 / kref, .85 / kref, .3, .7, 1.0]):
            power = (1.0 - beta) + beta * reference
            name = "%s@%d" % (shape, index)
            record, arrays = operator_record(
                name, shape, family, "zero_phase_power_path", power=power,
                family=family, theta=float(theta), beta=float(beta), kind="physical_power")
            operators.append((record, arrays))
    radius = halfplane()
    for shape, kind, parameter in R4:
        scale = tune_rc(kind, parameter, radius, .92)
        reference = make_profile(kind, parameter, scale, radius)
        for index, beta in enumerate([.35 / .92, .60 / .92, .85 / .92, .3, .7, 1.0]):
            power = (1.0 - beta) + beta * reference
            record, arrays = operator_record(
                "%s@%d" % (shape, index), shape, shape, "zero_phase_power_path", power=power,
                fid=shape, kind=kind, par=float(parameter), scale=float(scale), beta=float(beta))
            operators.append((record, arrays))
    return operators


def rotated_grid(angle):
    coordinates_1d = np.arange(-31, 32, dtype=np.float64)
    x, y = np.meshgrid(coordinates_1d, coordinates_1d, indexing="ij")
    xr = np.cos(angle) * x + np.sin(angle) * y
    yr = -np.sin(angle) * x + np.cos(angle) * y
    return xr, yr


def physical_kernel(kind, scale, parameter):
    angle = float(parameter.get("angle", 0.0))
    x, y = rotated_grid(angle)
    ratio = float(parameter.get("ratio", 1.0))
    if kind == "moffat":
        kernel = (1.0 + (x ** 2 + y ** 2) / scale ** 2) ** (-float(parameter["alpha"]))
    elif kind == "moffat_anisotropic":
        radius2 = x ** 2 + (y / ratio) ** 2
        kernel = (1.0 + radius2 / scale ** 2) ** (-float(parameter["alpha"]))
    elif kind == "gaussian_anisotropic":
        kernel = np.exp(-0.5 * (x ** 2 + (y / ratio) ** 2) / scale ** 2)
    elif kind in {"defocus_disk", "defocus_ellipse"}:
        offsets = (np.arange(16, dtype=np.float64) + .5) / 16.0 - .5
        kernel = np.zeros_like(x)
        for dx in offsets:
            for dy in offsets:
                radius2 = (x + dx) ** 2 + ((y + dy) / ratio) ** 2
                kernel += (radius2 <= scale ** 2).astype(np.float64)
        kernel /= 256.0
    elif kind == "motion":
        along = np.linspace(-scale / 2.0, scale / 2.0, 33)
        kernel = np.zeros_like(x)
        for position in along:
            perpendicular2 = (x - position) ** 2 + y ** 2
            kernel += np.exp(-0.5 * perpendicular2 / .35 ** 2)
        kernel /= len(along)
    elif kind == "airy":
        radius = np.sqrt(x ** 2 + y ** 2)
        z = np.pi * radius / scale
        kernel = np.ones_like(radius)
        nonzero = np.abs(z) > 1e-10
        kernel[nonzero] = (2.0 * j1(z[nonzero]) / z[nonzero]) ** 2
    else:
        raise ValueError(kind)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.shape != (63, 63) or not np.isfinite(kernel).all() or np.min(kernel) < 0:
        raise RuntimeError("Invalid direct physical PSF")
    total = float(kernel.sum())
    if total <= 0:
        raise RuntimeError("Zero-mass physical PSF")
    return kernel / total


def tuned_physical_operators():
    operators = []
    for shape, kind, parameter, category in PHYSICAL:
        scales = []
        for target in TARGET_U:
            lo, hi = (.25 if kind.startswith("defocus") else .001), 64.0
            u_lo = coordinates(np.abs(np.fft.rfft2(np.pad(
                physical_kernel(kind, lo, parameter), ((1, 0), (1, 0))))) ** 2)[0]
            u_hi = coordinates(np.abs(np.fft.rfft2(np.pad(
                physical_kernel(kind, hi, parameter), ((1, 0), (1, 0))))) ** 2)[0]
            if not u_lo >= target >= u_hi:
                raise RuntimeError("Cannot bracket %s target %g: %g/%g" %
                                   (shape, target, u_lo, u_hi))
            best = None
            for _ in range(70):
                mid = np.sqrt(lo * hi)
                kernel = physical_kernel(kind, mid, parameter)
                padded = np.zeros((64, 64), dtype=np.float64)
                padded[:63, :63] = kernel
                u = float((np.abs(np.fft.rfft2(padded)) ** 2).mean())
                error = abs(u - target)
                if best is None or error < best[0]:
                    best = (error, mid, kernel, u)
                if u > target:
                    lo = mid
                else:
                    hi = mid
            error, scale, kernel, measured = best
            scales.append(scale)
            record, arrays = operator_record(
                "%s@u%.3g" % (shape, target), shape, category, "direct_spatial_psf",
                kernel=kernel, kind=kind, parameters={key: float(value) for key, value in parameter.items()},
                scale=float(scale), target_u_rfft=float(target), target_absolute_error=float(error),
                kernel_sum=float(kernel.sum()), kernel_min=float(kernel.min()),
                kernel_max=float(kernel.max()))
            operators.append((record, arrays))
        if not np.all(np.diff(scales) < 0):
            raise RuntimeError("Physical scale path is not monotone for " + shape)
    return operators


def public_operator(record):
    answer = {key: value for key, value in record.items() if key != "kernel"}
    return answer


def transfer(operator, arrays, device):
    if "power" in arrays:
        return torch.from_numpy(np.sqrt(arrays["power"])).to(device)[None, None]
    padded = np.zeros((64, 64), dtype=np.float64)
    padded[:63, :63] = arrays["kernel"]
    return torch.from_numpy(np.fft.fft2(padded)).to(device)[None, None]


def apply_transfer(images, response, direct):
    if direct:
        filtered = torch.fft.ifft2(torch.fft.fft2(images.to(torch.float64), dim=(-2, -1))
                                   * response, dim=(-2, -1)).real
    else:
        filtered = torch.fft.irfft2(torch.fft.rfft2(images.to(torch.float64), dim=(-2, -1))
                                    * response, s=(64, 64), dim=(-2, -1))
    return filtered.to(torch.float32)
