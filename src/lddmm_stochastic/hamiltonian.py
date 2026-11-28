"""Hamiltonian shooting integrators, ambient grid advection, and small-deformation splines."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .kernels import kernel_grad_coeff, kernel_mv, multi_gaussian_kernel


@dataclass
class SimulationResult:
    """Outputs from Hamiltonian or Stochastic Langevin LDDMM integration."""

    q_final: torch.Tensor
    p_final: torch.Tensor
    q_trajectory: torch.Tensor | None
    p_trajectory: torch.Tensor | None
    grid_final: torch.Tensor | None
    energies: torch.Tensor | None


def hamiltonian_energy(
    q: torch.Tensor,
    p: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """LDDMM kinetic Hamiltonian ``H(q, p) = 0.5 * sum_{ij} K(q_i, q_j) <p_i, p_j>``."""
    vel = kernel_mv(q, q, p, sigmas)
    return 0.5 * torch.sum(p * vel)


def hamiltonian_rhs(
    q: torch.Tensor,
    p: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    damping: float | torch.Tensor = 0.0,
    damping_mode: str = "kernel",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Hamiltonian vector field ``(dq/dt, dp/dt)`` without nested autograd overhead.

    ``dq/dt = grad_p H = K(q, q) p`` and
    ``dp/dt = -grad_q H - gamma * D(q, p)`` where ``D = K(q, q) p`` (``"kernel"``) or ``D = p`` (``"diagonal"``).
    """
    vel = kernel_mv(q, q, p, sigmas)  # (N, d)
    p_dot_p = p @ p.T  # (N, N)
    coeff = kernel_grad_coeff(q, q, sigmas)  # (N, N)
    diff = q[:, None, :] - q[None, :, :]  # (N, N, d)
    dp_geodesic = torch.sum((coeff * p_dot_p)[..., None] * diff, dim=1)

    if isinstance(damping, torch.Tensor) or float(damping) != 0.0:
        if damping_mode == "kernel":
            dp = dp_geodesic - damping * vel
        elif damping_mode == "diagonal":
            dp = dp_geodesic - damping * p
        else:
            raise ValueError(f"Unknown damping_mode: {damping_mode!r}")
    else:
        dp = dp_geodesic
    return vel, dp


def integrate_geodesic(
    q0: torch.Tensor,
    p0: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    n_steps: int = 30,
    deltat: float = 1.0,
    method: str = "ralston",
    damping: float | torch.Tensor = 0.0,
    damping_mode: str = "kernel",
    noise_std: float | torch.Tensor = 0.0,
    noise_path: torch.Tensor | None = None,
    grid_points: torch.Tensor | None = None,
    return_trajectory: bool = False,
    seed: int = 0,
) -> SimulationResult:
    """Integrate Hamiltonian / Langevin LDDMM ODE or SDE over ``[0, deltat]``."""
    dt = float(deltat) / float(n_steps)
    sqrt_dt = float(np.sqrt(dt))

    q = q0.clone()
    p = p0.clone()
    g = None if grid_points is None else grid_points.clone()

    is_stochastic = (isinstance(noise_std, torch.Tensor) or float(noise_std) != 0.0) or (noise_path is not None)
    effective_method = "euler" if (is_stochastic and method == "ralston") else method

    gen: torch.Generator | None = None
    if noise_path is None and is_stochastic:
        gen = torch.Generator(device=q.device)
        gen.manual_seed(seed)

    q_traj = [q.detach().clone()] if return_trajectory else None
    p_traj = [p.detach().clone()] if return_trajectory else None
    energies = [hamiltonian_energy(q, p, sigmas).detach().clone()] if return_trajectory else None

    for step in range(n_steps):
        if is_stochastic:
            if noise_path is not None:
                dW = noise_path[step]
            else:
                dW = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=gen) * sqrt_dt
            noise_inc = noise_std * dW
        else:
            noise_inc = None

        if effective_method == "euler":
            dq, dp = hamiltonian_rhs(q, p, sigmas, damping=damping, damping_mode=damping_mode)
            if g is not None:
                dg = kernel_mv(g, q, p, sigmas)
                g = g + dt * dg
            q = q + dt * dq
            p = p + dt * dp
            if noise_inc is not None:
                p = p + noise_inc
        elif effective_method == "ralston":
            dq1, dp1 = hamiltonian_rhs(q, p, sigmas, damping=damping, damping_mode=damping_mode)
            q_mid = q + (2.0 / 3.0) * dt * dq1
            p_mid = p + (2.0 / 3.0) * dt * dp1
            dq2, dp2 = hamiltonian_rhs(q_mid, p_mid, sigmas, damping=damping, damping_mode=damping_mode)
            if g is not None:
                dg1 = kernel_mv(g, q, p, sigmas)
                g_mid = g + (2.0 / 3.0) * dt * dg1
                dg2 = kernel_mv(g_mid, q_mid, p_mid, sigmas)
                g = g + 0.25 * dt * (dg1 + 3.0 * dg2)
            q = q + 0.25 * dt * (dq1 + 3.0 * dq2)
            p = p + 0.25 * dt * (dp1 + 3.0 * dp2)
        else:
            raise ValueError(f"Unknown integration method: {effective_method!r}")

        if return_trajectory:
            q_traj.append(q.detach().clone())
            p_traj.append(p.detach().clone())
            energies.append(hamiltonian_energy(q, p, sigmas).detach().clone())

    return SimulationResult(
        q_final=q,
        p_final=p,
        q_trajectory=torch.stack(q_traj) if q_traj is not None else None,
        p_trajectory=torch.stack(p_traj) if p_traj is not None else None,
        grid_final=g,
        energies=torch.stack(energies) if energies is not None else None,
    )


def compute_grid_jacobian_det(
    grid_deformed: np.ndarray,
    grid_shape: tuple[int, int],
    dx: float,
    dy: float,
    indexing: str = "ij",
) -> np.ndarray:
    """Compute central-difference 2D Jacobian determinant ``det D phi`` on a deformed grid."""
    gx = grid_deformed[:, 0].reshape(grid_shape)
    gy = grid_deformed[:, 1].reshape(grid_shape)
    if indexing == "ij":
        dgx_dx, dgx_dy = np.gradient(gx, dx, dy)
        dgy_dx, dgy_dy = np.gradient(gy, dx, dy)
    elif indexing == "xy":
        dgx_dy, dgx_dx = np.gradient(gx, dy, dx)
        dgy_dy, dgy_dx = np.gradient(gy, dy, dx)
    else:
        raise ValueError(f"Unknown indexing: {indexing!r}")
    return dgx_dx * dgy_dy - dgx_dy * dgy_dx


def small_deformation_spline(
    q0: torch.Tensor,
    q_target: torch.Tensor,
    grid_points: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    ridge: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-step linear RKHS spline interpolation ``phi(x) = x + K(x, q0) alpha``."""
    K_qq = multi_gaussian_kernel(q0, q0, sigmas)
    reg_mat = K_qq + ridge * torch.eye(q0.shape[0], dtype=q0.dtype, device=q0.device)
    alpha = torch.linalg.solve(reg_mat, q_target - q0)
    q_def = q0 + K_qq @ alpha
    g_def = grid_points + multi_gaussian_kernel(grid_points, q0, sigmas) @ alpha
    return q_def, g_def
