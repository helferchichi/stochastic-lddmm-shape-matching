"""Unit tests for analytic Hamiltonian LDDMM, diffeomorphism checks, and stochastic estimation."""

import numpy as np
import torch

from lddmm_stochastic import (
    compute_grid_jacobian_det,
    estimate_stochastic_forcing_map,
    expected_damping_energy_curve,
    hamiltonian_energy,
    hamiltonian_rhs,
    integrate_geodesic,
    match_shapes_lbfgs,
    small_deformation_spline,
)


def test_analytic_hamiltonian_rhs_matches_autograd_and_conserves_energy() -> None:
    torch.manual_seed(0)
    sigmas = [0.35, 1.0]
    q = torch.randn(18, 2, dtype=torch.float64, requires_grad=True)
    p = torch.randn(18, 2, dtype=torch.float64, requires_grad=True)

    H = hamiltonian_energy(q, p, sigmas)
    gp, gq = torch.autograd.grad(H, (p, q))

    dq_ana, dp_ana = hamiltonian_rhs(q.detach(), p.detach(), sigmas)
    assert torch.allclose(dq_ana, gp.detach(), atol=1e-11, rtol=1e-10)
    assert torch.allclose(dp_ana, -gq.detach(), atol=1e-11, rtol=1e-10)

    # Ralston 2nd-order integrator conserves deterministic Hamiltonian energy tightly
    sim = integrate_geodesic(q.detach(), 0.2 * p.detach(), sigmas, n_steps=40, method="ralston", return_trajectory=True)
    energies = sim.energies.numpy()
    rel_drift = np.max(np.abs(energies - energies[0])) / max(1e-12, float(energies[0]))
    assert rel_drift < 1e-4


def test_lddmm_grid_refinement_and_curve_matching() -> None:
    n = 36
    theta = torch.linspace(0.0, 2.0 * np.pi * (n - 1) / n, n, dtype=torch.float64)
    q0 = torch.column_stack([torch.cos(theta), torch.sin(theta)])
    # Large non-rigid stretching + 3-lobe deformation
    target = torch.column_stack([
        1.6 * torch.cos(theta) + 0.35 * torch.cos(3.0 * theta),
        0.75 * torch.sin(theta) + 0.35 * torch.sin(3.0 * theta),
    ])

    xs = torch.linspace(-1.6, 1.6, 19, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    grid = torch.column_stack([gx.ravel(), gy.ravel()])
    step = float(xs[1] - xs[0])

    # Small-deformation spline under narrow sigma can lose injectivity / fold grid under large displacement
    _, g_spline = small_deformation_spline(q0, target, grid, sigmas=[0.25], ridge=1e-4)
    jac_spline = compute_grid_jacobian_det(g_spline.numpy(), (19, 19), step, step, indexing="ij")
    assert jac_spline.min() < 0.0

    # Match curves and sample the numerical Jacobian on the fixed spatial grid.
    res_l2 = match_shapes_lbfgs(q0, target, sigmas=[0.4, 1.2], reg_weight=1e-3, n_steps=20, max_iter=50, loss_type="l2")
    assert res_l2.data_loss < 0.1

    deformed_grids = []
    for n_steps in (20, 40, 80):
        sim_grid = integrate_geodesic(
            q0, res_l2.p0, sigmas=[0.4, 1.2], n_steps=n_steps, method="ralston", grid_points=grid
        )
        deformed = sim_grid.grid_final.detach().numpy()
        jac_lddmm = compute_grid_jacobian_det(deformed, (19, 19), step, step, indexing="ij")
        assert jac_lddmm.min() > 0.0
        deformed_grids.append(deformed)

    coarse, finer, finest = deformed_grids
    coarse_change = np.linalg.norm(finer - coarse, axis=1).max()
    fine_change = np.linalg.norm(finest - finer, axis=1).max()
    assert fine_change < 0.5 * coarse_change

    # Correspondence-free RKHS MMD matching reduces residual shape discrepancy
    res_mmd = match_shapes_lbfgs(q0, target, sigmas=[0.4, 1.2], mmd_sigmas=[0.35, 1.0], reg_weight=1e-3, n_steps=20, max_iter=50, loss_type="mmd")
    assert res_mmd.data_loss < 0.05


def test_langevin_energy_balance_and_map_noise_recovery() -> None:
    n = 20
    theta = torch.linspace(0.0, 2.0 * np.pi * (n - 1) / n, n, dtype=torch.float64)
    q0 = torch.column_stack([torch.cos(theta), torch.sin(theta)])
    p0 = 0.25 * q0
    sigmas = [0.6]

    # Diagonal Langevin damping energy curve matches analytical OU envelope for small p
    t_end = 4.0
    n_steps = 80
    damping = 0.8
    noise_std = 0.12
    mean_energies = np.zeros(n_steps + 1)
    for sd in range(25):
        sim = integrate_geodesic(
            q0, p0, sigmas, n_steps=n_steps, deltat=t_end, method="euler", damping=damping, damping_mode="diagonal", noise_std=noise_std, return_trajectory=True, seed=sd
        )
        mean_energies += sim.energies.numpy()
    mean_energies /= 25.0
    t_grid = np.linspace(0.0, t_end, n_steps + 1)
    theory = expected_damping_energy_curve(q0, p0, sigmas, t_grid, damping=damping, noise_std=noise_std)
    # Check initial decay and steady-state floor agreement
    assert mean_energies[0] > mean_energies[-1]
    assert np.isclose(mean_energies[-1], theory[-1], rtol=0.35)

    # MAP forcing recovery strictly improves endpoint fit over deterministic zero-noise baseline
    target = torch.column_stack([1.25 * torch.cos(theta), 0.9 * torch.sin(theta)])
    det_res = match_shapes_lbfgs(q0, target, sigmas=[0.5, 1.2], reg_weight=1e-2, n_steps=16, max_iter=35)
    sim_true = integrate_geodesic(
        q0, det_res.p0, sigmas=[0.5, 1.2], n_steps=16, method="euler", damping=0.1, noise_std=0.12, seed=99
    )
    noisy_obs = sim_true.q_final + 0.02 * torch.randn_like(sim_true.q_final)

    det_baseline = integrate_geodesic(q0, det_res.p0, sigmas=[0.5, 1.2], n_steps=16, method="euler", damping=0.1, noise_std=0.0)
    det_rmse = float(torch.sqrt(torch.mean((det_baseline.q_final - noisy_obs) ** 2)).item())

    map_res = estimate_stochastic_forcing_map(
        q0, det_res.p0, noisy_obs, sigmas=[0.5, 1.2], n_steps=16, sigma_x=0.12, sigma_b=0.02, damping=0.1, max_iter=30
    )
    assert map_res.endpoint_rmse < 0.5 * det_rmse
