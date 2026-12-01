"""Landmark shooting, restoring potentials, and stepwise sensitivities."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from typing import Literal

import torch

from .hamiltonian import hamiltonian_rhs
from .kernels import kernel_mv

_State = tuple[torch.Tensor, ...]
_Bandwidths = float | Sequence[float] | torch.Tensor
_Method = Literal["euler", "midpoint", "ralston", "euler-maruyama"]


@dataclass(frozen=True)
class LandmarkTrajectory:
    """Landmark and passive-point paths indexed by time, point, and coordinate."""

    times: torch.Tensor
    positions: torch.Tensor
    momenta: torch.Tensor
    passive: torch.Tensor | None
    brownian_increments: torch.Tensor | None


@dataclass(frozen=True)
class AdjointResult:
    """Loss and its derivatives with respect to the initial state."""

    loss: torch.Tensor
    q0_grad: torch.Tensor
    p0_grad: torch.Tensor
    passive0_grad: torch.Tensor | None
    trajectory: LandmarkTrajectory


def _compatible_tensor(name: str, tensor: torch.Tensor, reference: torch.Tensor) -> None:
    if tensor.dtype != reference.dtype or tensor.device != reference.device:
        raise ValueError(f"{name} must share the dtype and device of q0")


class _Simulation:
    def __init__(
        self,
        q0: torch.Tensor,
        p0: torch.Tensor,
        sigmas: _Bandwidths,
        *,
        n_steps: int = 32,
        duration: float = 1.0,
        method: _Method = "ralston",
        damping: float | torch.Tensor = 0.0,
        damping_mode: str = "diagonal",
        restoring_target: torch.Tensor | None = None,
        stiffness: float | torch.Tensor = 0.0,
        passive_points: torch.Tensor | None = None,
        noise_std: float | torch.Tensor = 0.0,
        brownian_increments: torch.Tensor | None = None,
        seed: int = 0,
    ) -> None:
        if q0.ndim != 2 or not q0.numel() or p0.shape != q0.shape or not q0.is_floating_point():
            raise ValueError("q0 and p0 must have the same nonempty floating-point (n, d) shape")
        _compatible_tensor("p0", p0, q0)
        if not isinstance(n_steps, int) or n_steps <= 0 or not math.isfinite(duration) or duration <= 0:
            raise ValueError("n_steps must be a positive integer and duration must be positive and finite")
        if method not in ("euler", "midpoint", "ralston", "euler-maruyama"):
            raise ValueError(f"Unknown integration method: {method!r}")
        if damping_mode not in ("kernel", "diagonal"):
            raise ValueError(f"Unknown damping mode: {damping_mode!r}")

        widths = torch.as_tensor(sigmas, dtype=q0.dtype, device=q0.device).reshape(-1)
        if not widths.numel() or not torch.all(torch.isfinite(widths) & (widths > 0)):
            raise ValueError("sigmas must contain positive finite bandwidths")
        for name, value in (("damping", damping), ("stiffness", stiffness), ("noise_std", noise_std)):
            if isinstance(value, torch.Tensor):
                _compatible_tensor(name, value, q0)
                if value.ndim != 0:
                    raise ValueError(f"{name} must be a scalar")
                scalar = float(value.detach())
            else:
                scalar = float(value)
            if not math.isfinite(scalar) or scalar < 0:
                raise ValueError(f"{name} must be nonnegative and finite")

        if restoring_target is not None:
            _compatible_tensor("restoring_target", restoring_target, q0)
            if restoring_target.shape not in (q0.shape, (n_steps + 1, *q0.shape)):
                raise ValueError("restoring_target must have shape (n, d) or (n_steps + 1, n, d)")
        elif isinstance(stiffness, torch.Tensor) or stiffness != 0:
            raise ValueError("stiffness requires a restoring_target")
        if passive_points is not None:
            _compatible_tensor("passive_points", passive_points, q0)
            if passive_points.ndim != 2 or passive_points.shape[1] != q0.shape[1]:
                raise ValueError("passive_points must have shape (m, d)")

        dt = duration / n_steps
        stochastic = isinstance(noise_std, torch.Tensor) or noise_std != 0
        if method != "euler-maruyama" and (brownian_increments is not None or stochastic):
            raise ValueError("Brownian forcing requires method='euler-maruyama'")
        if brownian_increments is not None:
            _compatible_tensor("brownian_increments", brownian_increments, q0)
            if brownian_increments.shape != (n_steps, *p0.shape):
                raise ValueError("brownian_increments must have shape (n_steps, n, d)")
        elif stochastic:
            generator = torch.Generator(device=q0.device).manual_seed(seed)
            brownian_increments = math.sqrt(dt) * torch.randn(
                (n_steps, *p0.shape), dtype=q0.dtype, device=q0.device, generator=generator
            )

        self.initial_state = (q0, p0) if passive_points is None else (q0, p0, passive_points)
        self.sigmas = widths
        self.n_steps = n_steps
        self.dt = dt
        self.times = torch.linspace(0.0, duration, n_steps + 1, dtype=q0.dtype, device=q0.device)
        self.method = method
        self.damping = damping
        self.damping_mode = damping_mode
        self.restoring_target = restoring_target
        self.stiffness = stiffness
        self.noise_std = noise_std
        self.brownian_increments = brownian_increments

    def _field(self, state: _State, index: int, fraction: float) -> _State:
        q, p, *passive = state
        dq, dp = hamiltonian_rhs(q, p, self.sigmas, damping=self.damping, damping_mode=self.damping_mode)
        target = self.restoring_target
        if target is not None:
            if target.ndim == 3:
                target = torch.lerp(target[index], target[index + 1], fraction)
            dp = dp - self.stiffness * (q - target)
        if passive:
            return dq, dp, kernel_mv(passive[0], q, p, self.sigmas)
        return dq, dp

    def step(self, state: _State, index: int) -> _State:
        dt = self.dt
        initial = self._field(state, index, 0.0)
        if self.method in ("euler", "euler-maruyama"):
            updated = tuple(value + dt * slope for value, slope in zip(state, initial, strict=True))
            if self.brownian_increments is not None:
                q, p, *passive = updated
                p = p + self.noise_std * self.brownian_increments[index]
                return q, p, *passive
            return updated

        fraction = 0.5 if self.method == "midpoint" else 2.0 / 3.0
        intermediate = tuple(
            value + fraction * dt * slope for value, slope in zip(state, initial, strict=True)
        )
        final = self._field(intermediate, index, fraction)
        if self.method == "midpoint":
            return tuple(value + dt * slope for value, slope in zip(state, final, strict=True))
        return tuple(
            value + dt * (first + 3.0 * second) / 4.0
            for value, first, second in zip(state, initial, final, strict=True)
        )

    def run(self) -> LandmarkTrajectory:
        states = [self.initial_state]
        for index in range(self.n_steps):
            states.append(self.step(states[-1], index))
        positions, momenta, *passive = (torch.stack(values) for values in zip(*states, strict=True))
        return LandmarkTrajectory(
            self.times, positions, momenta, passive[0] if passive else None, self.brownian_increments
        )


def simulate_landmarks(
    q0: torch.Tensor,
    p0: torch.Tensor,
    sigmas: _Bandwidths,
    *,
    n_steps: int = 32,
    duration: float = 1.0,
    method: _Method = "ralston",
    damping: float | torch.Tensor = 0.0,
    damping_mode: str = "diagonal",
    restoring_target: torch.Tensor | None = None,
    stiffness: float | torch.Tensor = 0.0,
    passive_points: torch.Tensor | None = None,
    noise_std: float | torch.Tensor = 0.0,
    brownian_increments: torch.Tensor | None = None,
    seed: int = 0,
) -> LandmarkTrajectory:
    """Integrate landmark and passive-point dynamics while retaining autograd.

    The quadratic potential contributes ``-stiffness * (q - restoring_target)``
    to the momentum derivative. A time-indexed target is linearly interpolated
    at the Runge–Kutta stages. Passive points follow the landmark velocity.
    Euler–Maruyama adds ``noise_std * dW`` to momentum at the end of each step,
    with supplied Brownian increments on variance-``dt`` scale.
    """
    return _Simulation(
        q0, p0, sigmas, n_steps=n_steps, duration=duration, method=method,
        damping=damping, damping_mode=damping_mode, restoring_target=restoring_target,
        stiffness=stiffness, passive_points=passive_points, noise_std=noise_std,
        brownian_increments=brownian_increments, seed=seed,
    ).run()


def discrete_adjoint(
    q0: torch.Tensor,
    p0: torch.Tensor,
    sigmas: _Bandwidths,
    objective: Callable[[LandmarkTrajectory], torch.Tensor],
    **simulation_kwargs,
) -> AdjointResult:
    """Differentiate the same numerical steps used by :func:`simulate_landmarks`.

    The objective may depend on several observation times or on passive
    trajectories. The forward sweep stores the states without a derivative
    graph. The backward sweep rebuilds each step to compute the transposed
    Jacobian product and adds the loss gradient at that time. In a stochastic
    run the adjoint is conditional on the same sampled or supplied increments.
    """
    with torch.no_grad():
        simulation = _Simulation(q0, p0, sigmas, **simulation_kwargs)
        trajectory = simulation.run()
    paths = (trajectory.positions, trajectory.momenta)
    if trajectory.passive is not None:
        paths = (*paths, trajectory.passive)

    with torch.enable_grad():
        leaves = tuple(path.detach().requires_grad_() for path in paths)
        loss = objective(replace(
            trajectory, positions=leaves[0], momenta=leaves[1],
            passive=leaves[2] if len(leaves) == 3 else None,
        ))
        if loss.ndim != 0:
            raise ValueError("objective must return a scalar tensor")
        if loss.requires_grad:
            direct = torch.autograd.grad(loss, leaves, allow_unused=True, materialize_grads=True)
        else:
            direct = tuple(torch.zeros_like(path) for path in paths)

        adjoint = tuple(grad[-1] for grad in direct)
        for index in range(simulation.n_steps - 1, -1, -1):
            state = tuple(path[index].detach().requires_grad_() for path in paths)
            following = simulation.step(state, index)
            propagated = torch.autograd.grad(following, state, grad_outputs=adjoint)
            adjoint = tuple(g + local[index] for g, local in zip(propagated, direct, strict=True))

    return AdjointResult(
        loss.detach(), adjoint[0].detach(), adjoint[1].detach(),
        adjoint[2].detach() if len(adjoint) == 3 else None, trajectory,
    )
