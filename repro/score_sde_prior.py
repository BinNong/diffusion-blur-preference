"""Official continuous CIFAR NCSN++ loading and validated VE flow utilities."""

import hashlib
import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
sys.path.insert(0, os.path.join(PROJ, "code", "score_sde_pytorch"))
from putils.convolution import AiryDisc, DefocusBlur, GaussianBlur, MotionBlur


def load_official_model():
    from configs.ve.cifar10_ncsnpp_continuous import get_config
    from models.ema import ExponentialMovingAverage
    from models.ncsnpp import NCSNpp

    with open(os.path.join(PROJ, "results", "score_sde_asset.json")) as handle:
        asset = json.load(handle)
    path = os.path.join(PROJ, asset["local_path"])
    if not os.path.isfile(path):
        raise RuntimeError("S0 official NCSN++ checkpoint is unavailable")
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != asset["sha256"] or os.path.getsize(path) != asset["bytes"]:
        raise RuntimeError("S0 checkpoint size/hash mismatch")
    config = get_config()
    if config.data.centered or config.model.name != "ncsnpp" or not config.training.continuous:
        raise RuntimeError("S0 unexpected model/data protocol")
    if config.data.image_size != 32 or config.model.sigma_min != 0.01:
        raise RuntimeError("S0 resolution/noise-floor mismatch")
    model = NCSNpp(config)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
    model.load_state_dict(weights, strict=True)
    ema = ExponentialMovingAverage(model.parameters(), decay=config.model.ema_rate)
    ema.load_state_dict(checkpoint["ema"])
    ema.copy_to(model.parameters())
    model = model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    metadata = {"asset": asset, "config": {
        "image_size": config.data.image_size, "centered": config.data.centered,
        "continuous": config.training.continuous, "sde": config.training.sde,
        "sigma_min": config.model.sigma_min, "sigma_max": config.model.sigma_max,
        "ema_rate": config.model.ema_rate, "scale_by_sigma": config.model.scale_by_sigma,
        "nf": config.model.nf, "ch_mult": list(config.model.ch_mult),
        "num_res_blocks": config.model.num_res_blocks}}
    return model, metadata


def score_function(model, image, sigma):
    if float(sigma) < 0.01:
        raise ValueError("Continuous CIFAR NCSN++ sigma below its training floor")
    labels = torch.full((image.shape[0],), float(sigma), dtype=image.dtype,
                        device=image.device)
    return model(image, labels)


def ve_flow(model, image, sigma):
    return -float(sigma) * score_function(model, image, sigma)


def kernel_power_32(family, theta, full=False):
    size = 32
    if family == "lowpass":
        frequency = np.fft.fftfreq(size) * size
        fx, fy = np.meshgrid(frequency, frequency, indexing="ij")
        radius = np.sqrt(fx ** 2 + fy ** 2)
        spectrum = radius if full else radius[:, :size // 2 + 1]
        power = (spectrum <= theta * radius.max()).astype(np.float64)
        return torch.from_numpy(power)[None, None]
    cls = {"gaussian": GaussianBlur, "defocus": DefocusBlur,
           "airy": AiryDisc, "motion": MotionBlur}[family]
    kernel = cls(kernel_size=15, device="cpu", dtype=torch.float64).kernel(float(theta))
    if kernel.ndim == 2:
        kernel = kernel[None, None]
    if family != "lowpass":
        if abs(float(kernel.sum()) - 1.0) > 1e-10:
            raise RuntimeError("S0 kernel normalisation failed")
        if float((kernel - kernel.flip(-1).flip(-2)).abs().max()) > 1e-10:
            raise RuntimeError("S0 kernel symmetry failed")
    pad = torch.zeros((1, 1, size, size), dtype=torch.float64)
    kh, kw = kernel.shape[-2:]
    pad[:, :, (size-kh)//2:(size-kh)//2+kh, (size-kw)//2:(size-kw)//2+kw] = kernel
    transform = torch.fft.fft2 if full else torch.fft.rfft2
    return transform(pad, dim=(-2, -1)).abs().square()


def apply_power_32(image, power):
    return torch.fft.irfft2(torch.fft.rfft2(image, dim=(-2, -1)) * power.sqrt(),
                            s=image.shape[-2:], dim=(-2, -1))
