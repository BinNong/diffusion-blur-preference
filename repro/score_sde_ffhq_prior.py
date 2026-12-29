"""Official google/ncsnpp-ffhq-256 VE model and native-256 spectral operators."""

import hashlib
import json
import os
import sys

import numpy as np
import torch
from diffusers import UNet2DModel

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "code", "blind_deblur_diffusion"))
sys.path.insert(0, os.path.join(PROJ, "repro"))
from score_sde_prior import apply_power_32 as apply_power


def load_ffhq_model(device="cuda"):
    with open(os.path.join(PROJ, "results", "score_sde_ffhq_asset.json")) as handle:
        asset = json.load(handle)
    relative = asset["files"]["diffusion_pytorch_model.bin"]["path"]
    path = os.path.join(PROJ, relative)
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != asset["expected_weight_sha256"]:
        raise RuntimeError("Official FFHQ VE checkpoint hash mismatch")
    model = UNet2DModel.from_pretrained(
        os.path.join(PROJ, "ckpt", "ncsnpp_ffhq_256"), local_files_only=True)
    if model.config.sample_size != 256:
        raise RuntimeError("Native FFHQ model resolution mismatch")
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    metadata = {"repository": asset["repository"], "revision": asset["revision"],
                "device": str(device),
                "weight_sha256": digest, "pipeline": asset["pipeline_class"],
                "scheduler": asset["scheduler"], "center_input_sample": model.config.center_input_sample,
                "input_range": "[0,1] as in official ScoreSdeVePipeline",
                "note": "Scheduler sigma_max=380 for this official converted checkpoint"}
    return model, metadata


def score_function(model, image, sigma):
    if float(sigma) < 0.01:
        raise ValueError("Sigma below the official model's training floor")
    labels = torch.full((image.shape[0],), float(sigma), dtype=image.dtype,
                        device=image.device)
    return model(image, labels).sample


def ve_flow(model, image, sigma):
    return -float(sigma) * score_function(model, image, sigma)


def kernel_power_256(family, theta, full=False):
    from putils.convolution import AiryDisc, DefocusBlur, GaussianBlur, MotionBlur
    size = 256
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
    if abs(float(kernel.sum()) - 1.0) > 1e-10:
        raise RuntimeError("Kernel normalisation failed")
    if float((kernel - kernel.flip(-1).flip(-2)).abs().max()) > 1e-10:
        raise RuntimeError("Kernel symmetry failed")
    pad = torch.zeros((1, 1, size, size), dtype=torch.float64)
    kh, kw = kernel.shape[-2:]
    pad[:, :, (size-kh)//2:(size-kh)//2+kh, (size-kw)//2:(size-kw)//2+kw] = kernel
    transform = torch.fft.fft2 if full else torch.fft.rfft2
    return transform(pad, dim=(-2, -1)).abs().square()
