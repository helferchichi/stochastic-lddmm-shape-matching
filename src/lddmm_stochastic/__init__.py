"""Deterministic and Stochastic Hamiltonian LDDMM for shape matching."""

from .hamiltonian import (
    SimulationResult,
    compute_grid_jacobian_det,
    hamiltonian_energy,
    hamiltonian_rhs,
    integrate_geodesic,
    small_deformation_spline,
)
from .kernels import kernel_grad_coeff, kernel_mv, multi_gaussian_kernel
from .matching import (
    MAPForcingResult,
    MatchingResult,
    estimate_stochastic_forcing_map,
    expected_damping_energy_curve,
    kernel_mmd_loss,
    landmark_l2_loss,
    match_shapes_lbfgs,
)

__all__ = [
    "MAPForcingResult",
    "MatchingResult",
    "SimulationResult",
    "compute_grid_jacobian_det",
    "estimate_stochastic_forcing_map",
    "expected_damping_energy_curve",
    "hamiltonian_energy",
    "hamiltonian_rhs",
    "integrate_geodesic",
    "kernel_grad_coeff",
    "kernel_mmd_loss",
    "kernel_mv",
    "landmark_l2_loss",
    "match_shapes_lbfgs",
    "multi_gaussian_kernel",
    "small_deformation_spline",
]
