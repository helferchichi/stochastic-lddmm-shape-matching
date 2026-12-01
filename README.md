# Stochastic Hamiltonian LDDMM & Shape Matching

Clean, CPU-portable PyTorch (`float64`) implementation of **Large Deformation Diffeomorphic Metric Mapping (LDDMM)**, **Hamiltonian Langevin Shape Dynamics**, and **MAP Stochastic Forcing Estimation**, consolidated and refactored from earlier research internship codebooks (`lddmm-internship` and MVA `lddmm-shape-matching`).

## Mathematical Overview

- **Reproducing-Kernel Hamiltonian Geodesics**: Landmark states $q_t \in \mathbb{R}^{N \times d}$ and conjugate momenta $p_t \in \mathbb{R}^{N \times d}$ evolve under multi-scale Gaussian kernel $K_\Sigma(x, y) = \sum_{s \in \Sigma} \exp\!\left(-\frac{\|x-y\|^2}{2s^2}\right) I_d$:
  $$H(q, p) = \frac{1}{2} \sum_{i,j=1}^N K_\Sigma(q_i, q_j)\,\langle p_i, p_j\rangle, \qquad \dot{q} = \nabla_p H(q, p), \qquad \dot{p} = -\nabla_q H(q, p).$$
- **Diffeomorphic Ambient Advection vs Small-Deformation Splines**: The smooth continuous flow ($\dot{g} = K_\Sigma(g, q_t) p_t$) is orientation preserving. Finite time steps can introduce folding. The [grid deformation notebook](notebooks/01_hamiltonian_geodesic_and_grid_folding.ipynb) compares sampled finite-difference Jacobian determinants for the RKHS spline and the LDDMM map and checks their sensitivity to time-step refinement.
- **Stochastic Langevin Hamiltonian Dynamics & Inverse Estimation**: Damped Brownian forcing on momenta
  $$\mathrm{d}p_t = \big(-\nabla_q H(q_t, p_t) - \gamma \, \Gamma(q_t, p_t)\big)\,\mathrm{d}t + \sigma_X \,\mathrm{d}W_t$$
  relaxes kinetic Hamiltonian energy along analytical Ornstein–Uhlenbeck envelopes and enables Maximum A Posteriori (MAP) Brownian trajectory estimation from noisy observed shapes.

## Key Engineering Refactors

1. **Modern CPU/GPU Portability**: Removed legacy `torch.set_default_tensor_type('torch.cuda.DoubleTensor')` calls and deprecated Colab installs; all modules run cleanly on CPU or GPU in `torch.float64`.
2. **Closed-Form Analytic Hamiltonian Vector Fields (`lddmm_stochastic.hamiltonian`)**: Replaced expensive double-backprop (`torch.autograd.grad(..., create_graph=True)`) inside time loops with exact analytical $\nabla_p H, -\nabla_q H$ expressions (unit-tested against `autograd` to `< 1e-11`), accelerating L-BFGS shooting and MAP optimization.
3. **Separated Physical Damping & Regularization**: Fixed legacy confusion between Langevin friction $\gamma$ and LDDMM kinetic penalty weight $\lambda_{\text{reg}} H(q_0, p_0)$, and added correspondence-free RKHS kernel MMD shape matching (`kernel_mmd_loss`).

## Repository Structure

```text
stochastic-lddmm-shape-matching/
├── notebooks/
│   ├── 01_hamiltonian_geodesic_and_grid_folding.ipynb    # LDDMM vs spline, sampled Jacobians under time-step refinement, energy drift
│   ├── 02_curve_matching_l2_vs_mmd.ipynb                 # Multi-scale kernel L-BFGS matching (L2 vs correspondence-free MMD)
│   └── 03_stochastic_langevin_and_map_estimation.ipynb   # Damped Langevin energy law & MAP Brownian forcing recovery
├── src/lddmm_stochastic/
│   ├── __init__.py
│   ├── kernels.py                                        # Multi-scale Gaussian kernels and spatial derivatives
│   ├── hamiltonian.py                                    # Analytic Hamiltonian RHS, Ralston/Euler-Maruyama, grid advection
│   └── matching.py                                       # L-BFGS LDDMM registration (L2 & MMD) & MAP noise estimation
├── tests/
│   └── test_lddmm.py
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
pytest -v
```

## References

- Arnaudon, A., Holm, D. D., & Sommer, S. (2019). *A Geometric Framework for Stochastic Shape Analysis*. *Foundations of Computational Mathematics* 19(3), 653–701.
