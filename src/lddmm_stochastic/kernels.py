"""Multi-scale isotropic Gaussian RKHS kernels for LDDMM landmark dynamics."""

from collections.abc import Sequence

import torch


def _normalize_sigmas(sigmas: float | Sequence[float] | torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(sigmas, torch.Tensor):
        return sigmas.to(device=ref.device, dtype=ref.dtype).reshape(-1)
    if isinstance(sigmas, (int, float)):
        return torch.tensor([float(sigmas)], device=ref.device, dtype=ref.dtype)
    return torch.tensor([float(s) for s in sigmas], device=ref.device, dtype=ref.dtype)


def multi_gaussian_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Evaluate sum-of-Gaussians kernel matrix ``K_{ij} = sum_s exp(-||x_i - y_j||^2 / (2 s^2))``."""
    s_t = _normalize_sigmas(sigmas, x)
    diff = x[:, None, :] - y[None, :, :]
    sq_dist = torch.sum(diff * diff, dim=-1)  # (N, M)
    inv_2s2 = 1.0 / (2.0 * s_t * s_t)
    return torch.sum(torch.exp(-sq_dist[..., None] * inv_2s2), dim=-1)


def kernel_mv(
    x: torch.Tensor,
    y: torch.Tensor,
    b: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Compute kernel convolution ``(K(x, y) b)_i = sum_j K(x_i, y_j) b_j``."""
    return multi_gaussian_kernel(x, y, sigmas) @ b


def kernel_grad_coeff(
    x: torch.Tensor,
    y: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Scalar factor ``sum_s s^{-2} exp(-||x_i - y_j||^2 / (2 s^2))`` for analytic ``-grad_x K``."""
    s_t = _normalize_sigmas(sigmas, x)
    diff = x[:, None, :] - y[None, :, :]
    sq_dist = torch.sum(diff * diff, dim=-1)
    inv_s2 = 1.0 / (s_t * s_t)
    weights = torch.exp(-0.5 * sq_dist[..., None] * inv_s2) * inv_s2
    return torch.sum(weights, dim=-1)
