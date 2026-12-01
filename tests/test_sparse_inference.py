import numpy as np
from scipy.stats import multivariate_normal
import torch

from lddmm_stochastic.linear_inference import (
    LangevinParameters,
    LinearLandmarkModel,
    fit_linear_landmark,
    smooth_linear_landmark,
)
from lddmm_stochastic.sparse_forcing import fit_sparse_forcing


def test_sparse_map_matches_gaussian_posterior_in_linear_reduction():
    model = LinearLandmarkModel(n_steps=12)
    params = LangevinParameters(0.6, 0.22, 0.03)
    steps = np.array([3, 8, 12])
    observations = np.array([0.245, 0.60, 0.59])
    posterior = smooth_linear_landmark(model, steps, observations, params)
    linear_q0 = torch.tensor([[model.q0]], dtype=torch.float64)
    linear_p0 = torch.tensor([[model.p0]], dtype=torch.float64)
    result = fit_sparse_forcing(
        linear_q0, linear_p0, 0.5, steps, torch.tensor(observations[:, None, None]),
        n_steps=model.n_steps, friction=params.friction,
        process_std=params.process_std, observation_std=params.observation_std,
        estimate_uncertainty=True,
    )
    assert result.converged
    assert result.total_cost < result.zero_forcing_cost
    np.testing.assert_allclose(result.trajectory.positions[:, 0, 0], posterior.position_mean, atol=1e-7)
    dt = model.duration / model.n_steps
    np.testing.assert_allclose(
        result.trajectory.brownian_increments[:, 0, 0] / np.sqrt(dt),
        posterior.innovation_mean, atol=1e-6,
    )
    assert posterior.innovation_cov[-1, -1] == 1.0
    assert result.uncertainty.observation_rank == len(steps)
    np.testing.assert_allclose(
        result.uncertainty.innovation_std[:, 0, 0].square(), np.diag(posterior.innovation_cov),
        atol=1e-10,
    )
    assert posterior.position_std[-1] > 0


def test_linear_likelihood_tracks_and_analytic_covariance():
    model = LinearLandmarkModel(n_steps=20)
    params = LangevinParameters(0.6, 0.25, 0.025)
    steps = np.array([4, 8, 15, 20])
    mean, response = model.position_response(params.friction, params.process_std)
    covariance = response[steps] @ response[steps].T + params.observation_std**2 * np.eye(len(steps))
    distribution = multivariate_normal(mean[steps], covariance)
    tracks = distribution.rvs(size=1024, random_state=np.random.default_rng(42))
    posterior = smooth_linear_landmark(model, steps, tracks[0], params)
    np.testing.assert_allclose(posterior.neg_log_likelihood, -distribution.logpdf(tracks[0]))
    result = fit_linear_landmark(model, steps, tracks)
    assert result.converged
    np.testing.assert_allclose(
        list(vars(result.parameters).values()), list(vars(params).values()), rtol=0.1,
    )


def test_missing_coordinates_do_not_enter_the_sparse_objective():
    q0 = torch.tensor([[-0.5, 0.0], [0.5, 0.0]], dtype=torch.float64)
    observations = torch.tensor([[[-0.48, float("nan")], [float("nan"), 0.05]]])
    fit = fit_sparse_forcing(q0, torch.zeros_like(q0), 0.5, [6], observations, n_steps=10)
    residual = fit.trajectory.positions[6][~torch.isnan(observations[0])] - observations[0][~torch.isnan(observations[0])]
    np.testing.assert_allclose(fit.observation_rmse, float(residual.square().mean().sqrt()))
    assert fit.total_cost < fit.zero_forcing_cost
