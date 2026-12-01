import numpy as np
import pytest
import torch

from lddmm_stochastic.internship_diagnostics import (
    diagonal_mean_energy,
    kinetic_energy_paths,
    two_landmark_log_gap_weight,
)


def test_energy_formula_for_balanced_noise_and_no_damping():
    times = np.array([0.0, 0.25, 1.0, 4.0])
    np.testing.assert_allclose(
        diagonal_mean_energy(
            times, 1.5, damping=1.0, noise_std=1.0, n_landmarks=3, dimension=2,
        ),
        1.5,
    )
    np.testing.assert_allclose(
        diagonal_mean_energy(
            times, 1.5, damping=0.0, noise_std=1.0, n_landmarks=3, dimension=2,
            kernel_diagonal=2,
        ),
        1.5 + 6.0 * times,
    )


def test_ensemble_includes_initial_energy_and_reuses_supplied_increments():
    # For one landmark with a unit kernel diagonal, the momentum update is
    # exactly p[k+1] = (1 - gamma * dt) * p[k] + sigma * dW[k].
    q0 = torch.zeros((1, 1), dtype=torch.float64)
    p0 = torch.ones_like(q0)
    increments = torch.tensor([0.5, 0.25, -0.5, 0.0], dtype=q0.dtype).reshape(2, 2, 1, 1)
    paths = kinetic_energy_paths(q0, p0, 1.0, increments, duration=1, damping=0.5, noise_std=2.0)
    expected_momenta = torch.tensor([[1.0, 1.75, 1.8125], [1.0, -0.25, -0.1875]], dtype=q0.dtype)
    torch.testing.assert_close(paths, 0.5 * expected_momenta.square())


def test_formal_gap_weight_has_the_collision_singularity():
    bandwidth, stiffness, beta, target = 0.6, 2.0, 3.0, 0.35
    small_gaps = np.array([1e-14, -1e-14])
    log_weights = two_landmark_log_gap_weight(
        small_gaps, bandwidth=bandwidth, target_gap=target,
        stiffness=stiffness, inverse_temperature=beta,
    )
    expected = bandwidth * np.exp(-beta * stiffness * target**2 / 4)
    np.testing.assert_allclose(np.exp(log_weights) * np.abs(small_gaps), expected, rtol=1e-12)
    assert two_landmark_log_gap_weight(
        [0.0], bandwidth=bandwidth, target_gap=target,
        stiffness=stiffness, inverse_temperature=beta,
    )[0] == pytest.approx(np.inf)
