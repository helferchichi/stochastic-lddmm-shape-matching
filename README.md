# Landmark Dynamics and Stochastic LDDMM

How can we fit a deformation, control a noisy shape trajectory, and infer what happened between a few observations? This project reconstructs the numerical experiments from my 2018–2019 L3 internship and includes later MVA shape-matching work. The internship experiments use synthetic landmarks and run on CPU with PyTorch.

## Internship experiments

| Notebook | What it reproduces and checks |
| --- | --- |
| [Shooting, adjoints, and restoring potentials](notebooks/04_internship_shooting_adjoint_and_potentials.ipynb) | Fits initial momenta from corresponding landmarks, checks the backward discrete adjoint against full autograd and finite differences, and compares Euler, midpoint and Ralston integration. [Shooting and passive advection figure](figures/internship-adjoint-shooting.png). |
| [Stochastic dynamics and elastic potentials](notebooks/05_internship_stochastic_potentials.ipynb) | Compares 300 Langevin trajectories with the continuous-time mean energy law, checks a one-landmark oscillator, and tracks a moving elastic reference. Computes the singular formal Gibbs weight as two landmarks approach collision. |
| [Inference from sparse observations](notebooks/06_internship_sparse_observation_inference.ipynb) | Fits a latent momentum forcing path from irregular, partially observed snapshots with known model parameters. Estimates local uncertainty and checks the optimizer against an exact one-landmark Gaussian reduction. |

In the four-landmark synthetic inference example, position RMSE at three withheld times was **0.0896** for open-loop dynamics, **0.0291** when fitting the endpoint alone, and **0.0138** when fitting four partial snapshots. The local observation Jacobian had rank **28** for **320** innovation coordinates, so a good position fit leaves many disturbances weakly constrained.

![Sparse snapshot inference and local uncertainty in the momentum innovations](figures/internship-sparse-forcing.png)

The original internship included a forward and backward shooting implementation, Langevin energy simulations, static and time-dependent elastic potentials, a two-landmark collision analysis, and exploratory joint estimation of disturbances, friction and noise variances. This reconstruction preserves those questions and uses a discrete adjoint, L-BFGS and synthetic examples to make the checks reproducible. The local Gauss–Newton uncertainty diagnostic and exact one-landmark likelihood are later validation tools. Reliable joint recovery of the parameters and noise path for interacting landmarks remained unresolved in the internship.

[Companion L3 notebooks](https://github.com/helferchichi/l3-landmark-dynamics) provide a shorter NumPy and SciPy walkthrough.

## Mathematical Overview

- **Reproducing-Kernel Hamiltonian Geodesics**: Landmark states $q_t \in \mathbb{R}^{N \times d}$ and conjugate momenta $p_t \in \mathbb{R}^{N \times d}$ evolve under multi-scale Gaussian kernel $K_\Sigma(x, y) = \sum_{s \in \Sigma} \exp\!\left(-\frac{\|x-y\|^2}{2s^2}\right) I_d$:
  $$H(q, p) = \frac{1}{2} \sum_{i,j=1}^N K_\Sigma(q_i, q_j)\,\langle p_i, p_j\rangle, \qquad \dot{q} = \nabla_p H(q, p), \qquad \dot{p} = -\nabla_q H(q, p).$$
- **Diffeomorphic Ambient Advection vs Small-Deformation Splines**: The smooth continuous flow ($\dot{g} = K_\Sigma(g, q_t) p_t$) is orientation preserving. Finite time steps can introduce folding. The [grid deformation notebook](notebooks/01_hamiltonian_geodesic_and_grid_folding.ipynb) compares sampled finite-difference Jacobian determinants for the RKHS spline and the LDDMM map and checks their sensitivity to time-step refinement.
- **Stochastic Langevin Hamiltonian Dynamics & Inverse Estimation**: Damped Brownian forcing on momenta
  $$\mathrm{d}p_t = \big(-\nabla_q H(q_t, p_t) - \gamma \, \Gamma(q_t, p_t)\big)\,\mathrm{d}t + \sigma_X \,\mathrm{d}W_t$$
  has an analytical mean kinetic energy law under diagonal friction and a constant kernel diagonal. The internship experiments also add a quadratic elastic potential with a static or time-dependent target.

## Key Engineering Refactors

1. **Modern CPU/GPU Portability**: Removed legacy `torch.set_default_tensor_type('torch.cuda.DoubleTensor')` calls and deprecated Colab installs; all modules run cleanly on CPU or GPU in `torch.float64`.
2. **Closed-Form Analytic Hamiltonian Vector Fields (`lddmm_stochastic.hamiltonian`)**: Replaced expensive double-backprop (`torch.autograd.grad(..., create_graph=True)`) inside time loops with exact analytical $\nabla_p H, -\nabla_q H$ expressions (unit-tested against `autograd` to `< 1e-11`), accelerating L-BFGS shooting and MAP optimization.
3. **Separated Physical Damping & Regularization**: Fixed legacy confusion between Langevin friction $\gamma$ and LDDMM kinetic penalty weight $\lambda_{\text{reg}} H(q_0, p_0)$, and added correspondence-free RKHS kernel MMD shape matching (`kernel_mmd_loss`).

## Code and later shape-matching demos

- [`internship_dynamics.py`](src/lddmm_stochastic/internship_dynamics.py) implements shooting with passive advection, elastic potentials, Brownian forcing, and a discrete adjoint for objectives at multiple times.
- [`internship_diagnostics.py`](src/lddmm_stochastic/internship_diagnostics.py) implements energy ensembles and the two-landmark collision diagnostic.
- [`sparse_forcing.py`](src/lddmm_stochastic/sparse_forcing.py) implements partially observed MAP trajectory inference and local uncertainty. [`linear_inference.py`](src/lddmm_stochastic/linear_inference.py) provides an exact likelihood and Gaussian smoother for the scalar reduction.
- The original public demos cover [grid advection and spline folding](notebooks/01_hamiltonian_geodesic_and_grid_folding.ipynb), [ordered versus correspondence-free matching](notebooks/02_curve_matching_l2_vs_mmd.ipynb), and [endpoint forcing estimation](notebooks/03_stochastic_langevin_and_map_estimation.ipynb).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
pytest -v
jupyter lab
```

Start with notebooks 04–06 for the internship experiments. Each notebook generates its own data and runs independently.

## References

- Trouvé, A., & Vialard, F.-X. (2012). [*Shape Splines and Stochastic Shape Evolutions*](https://arxiv.org/abs/1003.3895).
- Marsland, S., & Shardlow, T. (2017). [*Langevin Equations for Landmark Image Registration with Uncertainty*](https://doi.org/10.1137/16M1079282).
- Arnaudon, A., Holm, D. D., & Sommer, S. (2019). [*A Geometric Framework for Stochastic Shape Analysis*](https://doi.org/10.1007/s10208-018-9394-z). This work uses geometric noise in the transport equation. The internship experiments here use additive noise in the momentum equation.
