"""L-BFGS LDDMM shape matching (L2 and kernel MMD) and MAP stochastic forcing estimation."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
import torch

from .hamiltonian import hamiltonian_energy, integrate_geodesic
from .internship_diagnostics import diagonal_mean_energy
from .kernels import multi_gaussian_kernel


@dataclass
class MatchingResult:
    """Result of LDDMM initial-momentum optimization."""

    p0: torch.Tensor
    q_final: torch.Tensor
    q_trajectory: torch.Tensor
    kinetic_energy: float
    data_loss: float
    total_cost: float
    cost_history: np.ndarray


@dataclass
class MAPForcingResult:
    """Result of MAP Brownian forcing inference under noisy stochastic shooting."""

    dW_map: torch.Tensor
    q_recovered: torch.Tensor
    prior_cost: float
    data_cost: float
    total_cost: float
    endpoint_rmse: float


def landmark_l2_loss(q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ordered landmark sum-of-squared distances ``||q - target||_F^2``."""
    return torch.sum((q - target) ** 2)


def kernel_mmd_loss(
    q: torch.Tensor,
    target: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Correspondence-free squared RKHS MMD discrepancy between point clouds."""
    n = float(q.shape[0])
    m = float(target.shape[0])
    k_qq = multi_gaussian_kernel(q, q, sigmas).sum() / (n * n)
    k_tt = multi_gaussian_kernel(target, target, sigmas).sum() / (m * m)
    k_qt = multi_gaussian_kernel(q, target, sigmas).sum() / (n * m)
    return k_qq + k_tt - 2.0 * k_qt


def match_shapes_lbfgs(
    q0: torch.Tensor,
    target: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    reg_weight: float = 0.05,
    n_steps: int = 25,
    method: str = "ralston",
    loss_type: str = "l2",
    mmd_sigmas: float | Sequence[float] | torch.Tensor | None = None,
    max_iter: int = 80,
) -> MatchingResult:
    """Optimize initial momenta ``p0`` for LDDMM shape registration via SciPy L-BFGS-B."""
    q0_fixed = q0.detach()
    tgt_fixed = target.detach()
    data_sigmas = sigmas if mmd_sigmas is None else mmd_sigmas

    p0 = torch.zeros_like(q0_fixed, requires_grad=True)
    cost_history: list[float] = []

    def _objective(vec: np.ndarray) -> tuple[float, np.ndarray]:
        with torch.no_grad():
            p0.copy_(torch.from_numpy(vec).to(device=q0_fixed.device, dtype=q0_fixed.dtype).view_as(p0))
        if p0.grad is not None:
            p0.grad.zero_()

        sim = integrate_geodesic(q0_fixed, p0, sigmas=sigmas, n_steps=n_steps, method=method)
        energy = hamiltonian_energy(q0_fixed, p0, sigmas)
        if loss_type == "l2":
            d_loss = landmark_l2_loss(sim.q_final, tgt_fixed)
        elif loss_type == "mmd":
            d_loss = float(q0_fixed.shape[0]) * kernel_mmd_loss(sim.q_final, tgt_fixed, data_sigmas)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type!r}")

        total = reg_weight * energy + d_loss
        total.backward()
        val = float(total.detach().item())
        cost_history.append(val)
        grad_np = np.ascontiguousarray(p0.grad.detach().cpu().numpy().ravel(), dtype=np.float64)
        return val, grad_np

    x0 = np.ascontiguousarray(p0.detach().cpu().numpy().ravel(), dtype=np.float64)
    res = minimize(
        _objective,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8, "maxcor": 20},
    )

    p0_opt = torch.from_numpy(res.x).to(device=q0_fixed.device, dtype=q0_fixed.dtype).view_as(q0_fixed).detach()
    final_sim = integrate_geodesic(
        q0_fixed, p0_opt, sigmas=sigmas, n_steps=n_steps, method=method, return_trajectory=True
    )
    e_val = float(hamiltonian_energy(q0_fixed, p0_opt, sigmas).detach().item())
    if loss_type == "l2":
        d_val = float(landmark_l2_loss(final_sim.q_final, tgt_fixed).detach().item())
    else:
        d_val = float((float(q0_fixed.shape[0]) * kernel_mmd_loss(final_sim.q_final, tgt_fixed, data_sigmas)).detach().item())

    return MatchingResult(
        p0=p0_opt,
        q_final=final_sim.q_final.detach(),
        q_trajectory=final_sim.q_trajectory.detach(),
        kinetic_energy=e_val,
        data_loss=d_val,
        total_cost=reg_weight * e_val + d_val,
        cost_history=np.asarray(cost_history, dtype=float),
    )


def estimate_stochastic_forcing_map(
    q0: torch.Tensor,
    p0: torch.Tensor,
    observation: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    n_steps: int = 20,
    sigma_x: float = 0.08,
    sigma_b: float = 0.05,
    damping: float = 0.2,
    damping_mode: str = "kernel",
    max_iter: int = 50,
    init_dW: torch.Tensor | None = None,
) -> MAPForcingResult:
    """Infer MAP Brownian increments ``dW`` matching noisy endpoint shape ``observation``.

    Minimizes the Onsager-Machlup Gaussian action:
        ``0.5 * sum(dW^2) / dt + 0.5 * ||q_1(dW) - observation||_F^2 / sigma_b^2``.
    """
    dt = 1.0 / float(n_steps)
    q0_f = q0.detach()
    p0_f = p0.detach()
    obs_f = observation.detach()

    dW = (
        torch.zeros((n_steps, *p0_f.shape), dtype=q0_f.dtype, device=q0_f.device, requires_grad=True)
        if init_dW is None
        else init_dW.detach().clone().requires_grad_(True)
    )

    def _action_obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
        with torch.no_grad():
            dW.copy_(torch.from_numpy(vec).to(device=q0_f.device, dtype=q0_f.dtype).view_as(dW))
        if dW.grad is not None:
            dW.grad.zero_()

        sim = integrate_geodesic(
            q0_f,
            p0_f,
            sigmas=sigmas,
            n_steps=n_steps,
            method="euler",
            damping=damping,
            damping_mode=damping_mode,
            noise_std=sigma_x,
            noise_path=dW,
        )
        prior_term = 0.5 * torch.sum(dW * dW) / dt
        data_term = 0.5 * torch.sum((sim.q_final - obs_f) ** 2) / (sigma_b * sigma_b)
        total = prior_term + data_term
        total.backward()
        return (
            float(total.detach().item()),
            np.ascontiguousarray(dW.grad.detach().cpu().numpy().ravel(), dtype=np.float64),
        )

    res = minimize(
        _action_obj,
        np.ascontiguousarray(dW.detach().cpu().numpy().ravel(), dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8, "maxcor": 20},
    )

    dW_opt = torch.from_numpy(res.x).to(device=q0_f.device, dtype=q0_f.dtype).view_as(dW).detach()
    sim_rec = integrate_geodesic(
        q0_f,
        p0_f,
        sigmas=sigmas,
        n_steps=n_steps,
        method="euler",
        damping=damping,
        damping_mode=damping_mode,
        noise_std=sigma_x,
        noise_path=dW_opt,
    )
    prior_val = float((0.5 * torch.sum(dW_opt * dW_opt) / dt).item())
    data_val = float((0.5 * torch.sum((sim_rec.q_final - obs_f) ** 2) / (sigma_b * sigma_b)).item())
    rmse = float(torch.sqrt(torch.mean((sim_rec.q_final - obs_f) ** 2)).item())
    return MAPForcingResult(
        dW_map=dW_opt,
        q_recovered=sim_rec.q_final.detach(),
        prior_cost=prior_val,
        data_cost=data_val,
        total_cost=prior_val + data_val,
        endpoint_rmse=rmse,
    )


def expected_damping_energy_curve(
    q0: torch.Tensor,
    p0: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    t_grid: np.ndarray,
    damping: float,
    noise_std: float,
) -> np.ndarray:
    """Continuous-time mean kinetic energy for diagonal damping with additive noise.

    The Gaussian kernel has constant diagonal, so the trace in the Itô
    correction is independent of landmark positions. Euler-Maruyama energy
    averages approach this reference as the time step decreases.
    """
    with torch.no_grad():
        h0 = float(hamiltonian_energy(q0, p0, sigmas))
        diagonal = float(multi_gaussian_kernel(q0[:1], q0[:1], sigmas)[0, 0])
    return diagonal_mean_energy(
        t_grid, h0, damping=damping, noise_std=noise_std,
        n_landmarks=q0.shape[0], dimension=q0.shape[1], kernel_diagonal=diagonal,
    )
