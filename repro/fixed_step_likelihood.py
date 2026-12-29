"""Fixed-step RK4 probability-flow likelihood for review-3 numerical closure.

This is an independent time integrator for the SAME ODE and Gaussian terminal density used by
edm.prior.likelihood_fn, not an independent score model or a different likelihood definition.
The grid is geometric in sigma. As in likelihood_fn's reversed t_spans, integration starts at
t_spans[-1] (the data noise level) and ends at t_spans[0] (the Gaussian terminal noise level).
Image tensors are float32 as in the original; the divergence integral is accumulated in float64.
"""

import numpy as np
import torch

from edm.prior import get_div_fn


def likelihood_fixed_step(data, ode_flow, t_spans, steps, epsilon, rtol=None, atol=None):
    if steps < 1 or int(steps) != steps:
        raise ValueError("steps must be a positive integer")
    if rtol is not None or atol is not None:
        raise ValueError("Fixed-step RK4 uses a step count, not adaptive tolerances")
    start, end = map(float, t_spans)
    if start <= 0 or end <= 0 or start == end:
        raise ValueError("Geometric time grid needs distinct positive endpoints")
    times = np.geomspace(end, start, int(steps) + 1)
    image = data.detach().clone().float()
    batch = image.shape[0]
    delta = torch.zeros(batch, dtype=torch.float64, device=data.device)
    epsilon = epsilon.to(device=data.device, dtype=image.dtype)

    @torch.no_grad()
    def evaluate(state, time):
        drift = ode_flow(state, time)
        divergence = get_div_fn(lambda x, t: ode_flow(x, t))(state, time, epsilon)
        return drift.float(), divergence.to(torch.float64)

    for index in range(int(steps)):
        time = float(times[index])
        dt = float(times[index + 1] - times[index])
        k1_image, k1_delta = evaluate(image, time)
        k2_image, k2_delta = evaluate(image + 0.5 * dt * k1_image, time + 0.5 * dt)
        k3_image, k3_delta = evaluate(image + 0.5 * dt * k2_image, time + 0.5 * dt)
        k4_image, k4_delta = evaluate(image + dt * k3_image, time + dt)
        image = image + (dt / 6.0) * (k1_image + 2.0 * k2_image + 2.0 * k3_image + k4_image)
        delta = delta + (dt / 6.0) * (k1_delta + 2.0 * k2_delta + 2.0 * k3_delta + k4_delta)
        if not torch.isfinite(image).all() or not torch.isfinite(delta).all():
            raise RuntimeError("Non-finite fixed-step integration state")
    sigma_max = start
    n_scalars = int(np.prod(image.shape[1:]))
    log_terminal = (-n_scalars / 2.0 * np.log(2.0 * np.pi * sigma_max ** 2)
                    - image.square().sum(dim=(1, 2, 3)) / (2.0 * sigma_max ** 2))
    log_density = log_terminal.to(torch.float64) + delta
    return -log_density
