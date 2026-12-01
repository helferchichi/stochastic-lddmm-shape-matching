"""Fit Brownian momentum forcing from irregular landmark snapshots."""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
import torch

from .internship_dynamics import LandmarkTrajectory, simulate_landmarks
from .linear_inference import observation_indices


@dataclass(frozen=True)
class ForcingUncertainty:
    """Local Gaussian approximation in standardized innovation coordinates."""

    innovation_std: torch.Tensor
    observation_rank: int
    effective_dimension: float


@dataclass(frozen=True)
class SparseForcingFit:
    trajectory: LandmarkTrajectory
    observation_rmse: float
    prior_cost: float
    data_cost: float
    zero_forcing_cost: float
    iterations: int
    converged: bool
    message: str
    uncertainty: ForcingUncertainty | None

    @property
    def total_cost(self) -> float:
        return self.prior_cost + self.data_cost


def fit_sparse_forcing(
    q0: torch.Tensor,
    p0: torch.Tensor,
    sigmas: float | Sequence[float] | torch.Tensor,
    observation_steps: Sequence[int] | np.ndarray,
    observations: torch.Tensor,
    *,
    n_steps: int = 40,
    duration: float = 1.0,
    friction: float = 0.6,
    process_std: float = 0.25,
    observation_std: float = 0.025,
    restoring_target: torch.Tensor | None = None,
    stiffness: float = 0.0,
    max_iter: int = 100,
    estimate_uncertainty: bool = False,
) -> SparseForcingFit:
    """Find a local MAP path with known friction and noise scales.

    Snapshots have shape (n_observations, n_landmarks, dimension), with NaN
    entries indicating unobserved coordinates. The independent standard-normal
    optimization variables are scaled by sqrt(dt) before entering the forward
    model as Brownian increments. Initial position and momentum are held fixed.
    With estimate_uncertainty, use the Gauss-Newton precision I + J.T @ J,
    where J is the Jacobian of the observed residual divided by observation_std.
    """
    if n_steps < 1 or not math.isfinite(duration) or duration <= 0 or max_iter < 1:
        raise ValueError("n_steps, duration and max_iter must be positive")
    if not math.isfinite(process_std) or process_std <= 0:
        raise ValueError("process_std must be finite and positive")
    if not math.isfinite(observation_std) or observation_std <= 0:
        raise ValueError("observation_std must be finite and positive")
    indices = observation_indices(np.asarray(observation_steps), n_steps)
    if observations.shape != (len(indices), *q0.shape):
        raise ValueError("observations must have shape (n_observations, *q0.shape)")
    q0, p0 = q0.detach(), p0.detach()
    observed = observations.detach().to(device=q0.device, dtype=q0.dtype)
    mask = ~torch.isnan(observed)
    if not mask.any() or not torch.isfinite(observed[mask]).all():
        raise ValueError("observations must contain finite values or NaN for missing entries")
    steps = torch.as_tensor(indices, dtype=torch.long, device=q0.device)
    shape = (n_steps, *p0.shape)
    scale = math.sqrt(duration / n_steps)

    def simulate(innovations):
        return simulate_landmarks(
            q0, p0, sigmas,
            n_steps=n_steps, duration=duration, method="euler-maruyama",
            damping=friction, damping_mode="diagonal", noise_std=process_std,
            restoring_target=restoring_target, stiffness=stiffness,
            brownian_increments=scale * innovations,
        )

    def observed_residual(trajectory):
        return trajectory.positions.index_select(0, steps)[mask] - observed[mask]

    def forward(innovations):
        trajectory = simulate(innovations)
        residual = observed_residual(trajectory)
        prior = 0.5 * innovations.square().sum()
        data = 0.5 * (residual / observation_std).square().sum()
        return trajectory, residual, prior, data

    def objective(vector):
        innovations = torch.tensor(vector, device=q0.device, dtype=q0.dtype).reshape(shape)
        innovations.requires_grad_(True)
        _, _, prior, data = forward(innovations)
        cost = prior + data
        gradient, = torch.autograd.grad(cost, innovations)
        return float(cost.detach()), gradient.detach().cpu().double().numpy().ravel()

    start = np.zeros(math.prod(shape))
    with torch.no_grad():
        _, _, _, zero_data = forward(q0.new_zeros(shape))
    result = minimize(
        objective, start, jac=True, method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8},
    )
    with torch.no_grad():
        innovations = torch.as_tensor(result.x, device=q0.device, dtype=q0.dtype).reshape(shape)
        trajectory, residual, prior, data = forward(innovations)
    uncertainty = None
    if estimate_uncertainty:
        jacobian = torch.autograd.functional.jacobian(
            lambda x: observed_residual(simulate(x)) / observation_std,
            innovations,
            vectorize=True,
        ).reshape(residual.numel(), innovations.numel())
        _, singular_values, right_vectors = torch.linalg.svd(jacobian, full_matrices=False)
        shrinkage = 1.0 - 1.0 / (1.0 + singular_values.square())
        tolerance = singular_values[0] * max(jacobian.shape) * torch.finfo(jacobian.dtype).eps
        variances = 1.0 - shrinkage @ right_vectors.square()
        uncertainty = ForcingUncertainty(
            innovation_std=variances.clamp_min(0).sqrt().reshape(shape),
            observation_rank=int((singular_values > tolerance).sum()),
            effective_dimension=float(shrinkage.sum()),
        )
    return SparseForcingFit(
        trajectory, float(residual.square().mean().sqrt()), float(prior),
        float(data), float(zero_data), int(result.nit), bool(result.success), str(result.message),
        uncertainty,
    )
