"""Energy and collision diagnostics for the internship's Langevin models."""

import math
from collections.abc import Sequence

import numpy as np
import torch

from .hamiltonian import hamiltonian_energy
from .internship_dynamics import simulate_landmarks


def kinetic_energy_paths(
    q0: torch.Tensor,
    p0: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    brownian_increments: torch.Tensor,
    *,
    duration: float,
    damping: float,
    noise_std: float,
) -> torch.Tensor:
    """Simulate an unforced ensemble with diagonal friction.

    Increments have shape ``(n_paths, n_steps, n_landmarks, dimension)`` and
    variance ``duration / n_steps``. Reuse them across parameter settings for
    common random numbers. The result has shape ``(n_paths, n_steps + 1)``.
    """
    if brownian_increments.ndim != 4 or not brownian_increments.shape[0]:
        raise ValueError("brownian_increments must contain at least one path")
    n_steps = brownian_increments.shape[1]

    def energy(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return hamiltonian_energy(q, p, sigmas)

    def simulate_one(increments: torch.Tensor) -> torch.Tensor:
        path = simulate_landmarks(
            q0, p0, sigmas, n_steps=n_steps, duration=duration,
            method="euler-maruyama", damping=damping,
            noise_std=noise_std, brownian_increments=increments,
        )
        return torch.vmap(energy)(path.positions, path.momenta)

    return torch.vmap(simulate_one)(brownian_increments)


def diagonal_mean_energy(
    times: np.ndarray | Sequence[float],
    initial_energy: float,
    *,
    damping: float,
    noise_std: float,
    n_landmarks: int,
    dimension: int,
    kernel_diagonal: float = 1.0,
) -> np.ndarray:
    """Expected kinetic energy with diagonal friction and additive noise.

    The model is unforced apart from independent Brownian increments on the
    momenta. For a constant scalar kernel diagonal, the Itô injection rate is
    ``n_landmarks * dimension * kernel_diagonal * noise_std**2 / 2``.
    Kernel friction and elastic potentials require different energy laws.
    """
    times = np.asarray(times, dtype=float)
    if not np.all(np.isfinite(times) & (times >= 0)):
        raise ValueError("times must be finite and nonnegative")
    if not math.isfinite(initial_energy) or initial_energy < 0:
        raise ValueError("initial_energy must be finite and nonnegative")
    if not math.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and nonnegative")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    if n_landmarks < 1 or dimension < 1:
        raise ValueError("n_landmarks and dimension must be positive")
    if not math.isfinite(kernel_diagonal) or kernel_diagonal <= 0:
        raise ValueError("kernel_diagonal must be finite and positive")

    injection = n_landmarks * dimension * kernel_diagonal * noise_std**2 / 2
    if damping == 0:
        return initial_energy + injection * times
    decay = np.exp(-2 * damping * times)
    uptake = -np.expm1(-2 * damping * times) / (2 * damping)
    return initial_energy * decay + injection * uptake


def two_landmark_log_gap_weight(
    gaps: np.ndarray | Sequence[float],
    *,
    bandwidth: float,
    target_gap: float,
    stiffness: float,
    inverse_temperature: float,
) -> np.ndarray:
    """Unnormalized log Gibbs weight of the signed gap between 1D landmarks.

    Integrating the momenta contributes ``det(K)**(-1/2)``. Integrating the
    center coordinate for identical quadratic springs leaves an elastic term
    proportional to ``exp(-beta * stiffness * (gap - target_gap)**2 / 4)``.
    For a single Gaussian kernel, the result diverges like ``1/abs(gap)`` at
    collision and cannot be normalized on the full configuration space.
    """
    gaps = np.asarray(gaps, dtype=float)
    if not np.isfinite(gaps).all() or not math.isfinite(target_gap):
        raise ValueError("gaps and target_gap must be finite")
    if any(not math.isfinite(x) or x <= 0 for x in (bandwidth, stiffness, inverse_temperature)):
        raise ValueError("bandwidth, stiffness and inverse_temperature must be finite and positive")

    scaled_gaps = np.abs(gaps) / bandwidth
    log_kernel_det = np.full(gaps.shape, -np.inf)
    # The small-gap limit of log(1 - exp(-x**2)) is 2 * log(x).
    nonzero = gaps != 0
    small = nonzero & (scaled_gaps < 1e-8)
    regular = nonzero & ~small
    log_kernel_det[small] = 2 * (np.log(np.abs(gaps[small])) - math.log(bandwidth))
    with np.errstate(over="ignore"):
        log_kernel_det[regular] = np.log(-np.expm1(-scaled_gaps[regular] ** 2))
        elastic = inverse_temperature * stiffness * (gaps - target_gap) ** 2 / 4
    return -elastic - 0.5 * log_kernel_det
