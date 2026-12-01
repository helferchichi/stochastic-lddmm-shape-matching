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
from .internship_dynamics import AdjointResult, LandmarkTrajectory, discrete_adjoint, simulate_landmarks
from .linear_inference import (
    GaussianSmootherResult,
    LangevinParameters,
    LinearLandmarkModel,
    ParameterFit,
    fit_linear_landmark,
    smooth_linear_landmark,
)
from .matching import (
    MAPForcingResult,
    MatchingResult,
    estimate_stochastic_forcing_map,
    expected_damping_energy_curve,
    kernel_mmd_loss,
    landmark_l2_loss,
    match_shapes_lbfgs,
)
from .sparse_forcing import ForcingUncertainty, SparseForcingFit, fit_sparse_forcing

__all__ = [
    "AdjointResult",
    "ForcingUncertainty",
    "GaussianSmootherResult",
    "LandmarkTrajectory",
    "LangevinParameters",
    "LinearLandmarkModel",
    "MAPForcingResult",
    "MatchingResult",
    "ParameterFit",
    "SimulationResult",
    "SparseForcingFit",
    "compute_grid_jacobian_det",
    "discrete_adjoint",
    "estimate_stochastic_forcing_map",
    "expected_damping_energy_curve",
    "fit_linear_landmark",
    "fit_sparse_forcing",
    "hamiltonian_energy",
    "hamiltonian_rhs",
    "integrate_geodesic",
    "kernel_grad_coeff",
    "kernel_mmd_loss",
    "kernel_mv",
    "landmark_l2_loss",
    "match_shapes_lbfgs",
    "multi_gaussian_kernel",
    "simulate_landmarks",
    "small_deformation_spline",
    "smooth_linear_landmark",
]
