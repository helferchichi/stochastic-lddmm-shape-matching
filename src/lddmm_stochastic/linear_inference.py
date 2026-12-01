"""Exact inference for the internship's one-landmark Langevin reduction."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


@dataclass(frozen=True)
class LangevinParameters:
    friction: float
    process_std: float
    observation_std: float


def observation_indices(steps: np.ndarray, n_steps: int) -> np.ndarray:
    indices = np.asarray(steps)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or indices[0] < 0
        or indices[-1] > n_steps
        or np.any(indices[1:] <= indices[:-1])
    ):
        raise ValueError("observation steps must be increasing integers in [0, n_steps]")
    return indices


@dataclass(frozen=True)
class LinearLandmarkModel:
    """Scalar landmark with unit self-kernel and discrete Euler-Maruyama dynamics."""

    q0: float = 0.0
    p0: float = 1.0
    n_steps: int = 40
    duration: float = 1.0

    def position_response(self, friction: float, process_std: float) -> tuple[np.ndarray, np.ndarray]:
        """Return path mean and its linear map from independent N(0, 1) innovations."""
        if self.n_steps < 1 or not np.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("n_steps and duration must be positive")
        if not np.all(np.isfinite([friction, process_std])) or friction < 0 or process_std < 0:
            raise ValueError("friction and process_std must be finite and nonnegative")
        dt = self.duration / self.n_steps
        decay = 1.0 - dt * friction
        mean = np.empty(self.n_steps + 1)
        mean[0] = self.q0
        response = np.zeros((self.n_steps + 1, self.n_steps))
        momentum, p_response = self.p0, np.zeros(self.n_steps)
        for step in range(self.n_steps):
            mean[step + 1] = mean[step] + dt * momentum
            response[step + 1] = response[step] + dt * p_response
            momentum *= decay
            p_response *= decay
            p_response[step] += process_std * np.sqrt(dt)
        return mean, response


@dataclass(frozen=True)
class GaussianSmootherResult:
    position_mean: np.ndarray
    position_std: np.ndarray
    innovation_mean: np.ndarray
    innovation_cov: np.ndarray
    neg_log_likelihood: float


@dataclass(frozen=True)
class ParameterFit:
    parameters: LangevinParameters
    neg_log_likelihood: float
    converged: bool
    message: str


def _observation_system(model, indices, parameters):
    measurement_std = parameters.observation_std
    if not np.isfinite(measurement_std) or measurement_std <= 0:
        raise ValueError("observation_std must be finite and positive")
    mean, response = model.position_response(parameters.friction, parameters.process_std)
    observed_response = response[indices]
    covariance = observed_response @ observed_response.T
    covariance.flat[:: len(indices) + 1] += measurement_std**2
    return mean, response, observed_response, cho_factor(covariance, lower=True)


def _neg_log_likelihood(residual, solved, factor):
    normalizer = 0.5 * residual.shape[-1] * np.log(2.0 * np.pi)
    log_det_half = np.log(np.diag(factor[0])).sum()
    quadratic = 0.5 * np.sum(residual * solved.T, axis=-1)
    return float(np.mean(normalizer + log_det_half + quadratic))


def smooth_linear_landmark(
    model: LinearLandmarkModel,
    steps: np.ndarray,
    values: np.ndarray,
    parameters: LangevinParameters,
) -> GaussianSmootherResult:
    """Condition the full position and innovation paths on one sparse observation track."""
    indices = observation_indices(steps, model.n_steps)
    values = np.asarray(values, dtype=float)
    if values.shape != indices.shape or not np.isfinite(values).all():
        raise ValueError("values must contain one finite scalar per observation step")
    mean, response, obs_response, factor = _observation_system(model, indices, parameters)
    residual = values - mean[indices]
    solved = cho_solve(factor, residual)
    innovations = obs_response.T @ solved
    innovation_cov = np.eye(model.n_steps) - obs_response.T @ cho_solve(factor, obs_response)
    position_variance = np.einsum("ij,jk,ik->i", response, innovation_cov, response)
    return GaussianSmootherResult(
        position_mean=mean + response @ innovations,
        position_std=np.sqrt(np.maximum(position_variance, 0.0)),
        innovation_mean=innovations,
        innovation_cov=innovation_cov,
        neg_log_likelihood=_neg_log_likelihood(residual, solved, factor),
    )


def fit_linear_landmark(
    model: LinearLandmarkModel,
    steps: np.ndarray,
    tracks: np.ndarray,
    start: LangevinParameters = LangevinParameters(1.0, 0.1, 0.05),
    log_bounds: tuple[float, float] = (-7.0, 2.0),
) -> ParameterFit:
    """Fit shared positive parameters via the exact marginal likelihood of independent tracks."""
    indices = observation_indices(steps, model.n_steps)
    tracks = np.asarray(tracks, dtype=float)
    if tracks.ndim != 2 or not tracks.shape[0] or tracks.shape[1] != len(indices) or not np.isfinite(tracks).all():
        raise ValueError("tracks must have shape (n_tracks, n_observations) with finite entries")
    initial = np.array([start.friction, start.process_std, start.observation_std])
    if not np.isfinite(initial).all() or np.any(initial <= 0):
        raise ValueError("starting parameters must be finite and positive")

    def objective(log_parameters):
        params = LangevinParameters(*np.exp(log_parameters))
        mean, _, _, factor = _observation_system(model, indices, params)
        residual = tracks - mean[indices]
        return _neg_log_likelihood(residual, cho_solve(factor, residual.T), factor)

    optimization = minimize(objective, np.log(initial), method="L-BFGS-B", bounds=[log_bounds] * 3)
    return ParameterFit(
        LangevinParameters(*np.exp(optimization.x)),
        float(optimization.fun),
        bool(optimization.success),
        str(optimization.message),
    )
