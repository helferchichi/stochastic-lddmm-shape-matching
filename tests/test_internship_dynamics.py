import math

import pytest
import torch

from lddmm_stochastic.hamiltonian import integrate_geodesic
from lddmm_stochastic.internship_dynamics import discrete_adjoint, simulate_landmarks


@pytest.mark.parametrize("method", ["euler", "ralston"])
def test_unforced_forward_matches_existing_integrator(method):
    q0 = torch.tensor([[-0.4, 0.1], [0.6, -0.3]], dtype=torch.float64)
    p0 = torch.tensor([[0.15, 0.3], [0.05, 0.08]], dtype=q0.dtype)
    passive = torch.cat((q0, torch.zeros((1, 2), dtype=q0.dtype)))
    widths = [0.45, 0.9]
    legacy = integrate_geodesic(
        q0, p0, widths, n_steps=12, method=method, grid_points=passive, return_trajectory=True,
    )
    trajectory = simulate_landmarks(q0, p0, widths, n_steps=12, method=method, passive_points=passive)

    torch.testing.assert_close(trajectory.positions, legacy.q_trajectory)
    torch.testing.assert_close(trajectory.momenta, legacy.p_trajectory)
    torch.testing.assert_close(trajectory.passive[-1], legacy.grid_final)
    torch.testing.assert_close(trajectory.passive[:, :len(q0)], trajectory.positions)


def test_integrator_orders_on_one_landmark_with_quadratic_restoring_potential():
    q0 = torch.ones((1, 1), dtype=torch.float64)
    p0 = torch.zeros_like(q0)
    exact = torch.tensor([math.cos(1), -math.sin(1)], dtype=q0.dtype)
    for method, expected_order in [("euler", 1), ("midpoint", 2), ("ralston", 2)]:
        errors = []
        for n_steps in (16, 32):
            trajectory = simulate_landmarks(
                q0, p0, 0.5, n_steps=n_steps, method=method, restoring_target=p0, stiffness=1.0,
            )
            final = torch.cat((trajectory.positions[-1].flatten(), trajectory.momenta[-1].flatten()))
            errors.append(torch.linalg.vector_norm(final - exact).item())
        assert errors[0] / errors[1] == pytest.approx(2**expected_order, rel=0.07)


def test_midpoint_interpolates_moving_target():
    q0 = torch.zeros((1, 1), dtype=torch.float64)
    p0 = torch.ones_like(q0)
    target_path = torch.stack((q0, torch.full_like(q0, 2.0)))
    trajectory = simulate_landmarks(
        q0, p0, 1.0, n_steps=1, method="midpoint", restoring_target=target_path, stiffness=2.0,
    )
    # At the midpoint q=0.5 and target=1, so dp/dt=1.
    torch.testing.assert_close(trajectory.momenta[-1], torch.full_like(p0, 2.0))


def test_euler_maruyama_replays_momentum_increments_at_end_of_step():
    q0 = torch.tensor([[0.2]], dtype=torch.float64)
    p0 = torch.tensor([[0.4]], dtype=q0.dtype)
    increments = torch.tensor([[[0.5]], [[-0.1]]], dtype=q0.dtype)
    replay = simulate_landmarks(
        q0, p0, 1.0, n_steps=2, method="euler-maruyama", noise_std=0.8,
        brownian_increments=increments,
    )
    torch.testing.assert_close(replay.positions.flatten(), torch.tensor([0.2, 0.4, 0.8], dtype=q0.dtype))
    torch.testing.assert_close(replay.momenta.flatten(), torch.tensor([0.4, 0.8, 0.72], dtype=q0.dtype))

    seeded = simulate_landmarks(q0, p0, 1.0, n_steps=2, method="euler-maruyama", noise_std=0.8, seed=13)
    repeated = simulate_landmarks(
        q0, p0, 1.0, n_steps=2, method="euler-maruyama", noise_std=0.8,
        brownian_increments=seeded.brownian_increments,
    )
    torch.testing.assert_close(repeated.positions, seeded.positions)
    torch.testing.assert_close(repeated.momenta, seeded.momenta)


@pytest.mark.parametrize("method", ["midpoint", "euler-maruyama"])
def test_discrete_adjoint_matches_autograd_and_finite_difference(method):
    q0 = torch.tensor([[-0.35, 0.05], [0.55, -0.23]], dtype=torch.float64, requires_grad=True)
    p0 = torch.tensor([[0.15, 0.13], [0.08, 0.24]], dtype=q0.dtype, requires_grad=True)
    passive = torch.tensor([[0.1, 0.33]], dtype=q0.dtype, requires_grad=True)
    params = dict(n_steps=8, method=method, damping=0.4, restoring_target=q0.detach() + 0.1, stiffness=0.7)
    if method == "euler-maruyama":
        params.update(noise_std=0.22, seed=84)

    def cost(path):
        return (
            0.1 * (path.positions[0] + 0.03).square().sum()
            + (path.positions[3] - 0.1).square().sum()
            + 0.15 * path.momenta[-1].square().sum()
            + path.passive[-1].square().sum()
        )

    result = discrete_adjoint(q0, p0, 0.6, cost, passive_points=passive, **params)
    full_path = simulate_landmarks(q0, p0, 0.6, passive_points=passive, **params)
    objective = cost(full_path)
    expected = torch.autograd.grad(objective, (q0, p0, passive))
    torch.testing.assert_close(result.loss, objective.detach())
    for reported, reference in zip((result.q0_grad, result.p0_grad, result.passive0_grad), expected, strict=True):
        torch.testing.assert_close(reported, reference, rtol=1e-10, atol=1e-11)

    perturbation = torch.tensor([[0.1, -0.3], [-0.5, 0.7]], dtype=q0.dtype)
    eps = 1e-5
    with torch.no_grad():
        plus = cost(simulate_landmarks(q0, p0 + eps * perturbation, 0.6, passive_points=passive, **params))
        minus = cost(simulate_landmarks(q0, p0 - eps * perturbation, 0.6, passive_points=passive, **params))
    torch.testing.assert_close((plus - minus) / (2 * eps), (result.p0_grad * perturbation).sum())
