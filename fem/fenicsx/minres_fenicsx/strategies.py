r"""Strategies to solve the nonlinear system on one mesh.

Newton's method converges only from a good enough initial guess. A strategy decides where
Newton starts and, when it fails, what to try next:

* :class:`Direct`: on every mesh, apply Newton at the target value starting from the boundary
  lifting (optionally followed by a Newton homotopy). It needs no continuation parameter.
* :class:`Continuation`: on every mesh, solve the easy problem (for instance :math:`p = 2`,
  which is linear) and move the continuation parameter towards its target value, using each
  solution as the initial guess for the next value. The step can be fixed or reduced after a
  failure.
* :class:`NestedIteration`: on every mesh but the first, start from the solution on the
  previous mesh and apply Newton directly at the target value. Optionally a Newton homotopy
  is tried if the direct attempt fails, and a fallback strategy (typically a continuation) is
  used if everything else fails. With a continuation as fallback this is the *combined
  strategy*.

Every strategy returns an :class:`Outcome` with the total number of Newton iterations spent
on the mesh, including those of failed attempts.
"""

from dataclasses import dataclass, field

import numpy as np

from .newton import NewtonSettings, damped_newton


@dataclass
class Outcome:
    """What a strategy did on one mesh."""

    converged: bool
    iterations: int
    #: Short description: "linear", "newton", "continuation", "direct", "homotopy" or "fallback".
    method: str
    #: For continuations: the list of (parameter value, converged, iterations) tried.
    path: list = field(default_factory=list)


# --------------------------------------------------------------------------- helpers
def solve_linear(system, state, parameters):
    """Solve a linear problem: one Newton step from the boundary lifting is exact."""
    state.x.array[:] = system.lifting().x.array
    jacobian = system.jacobian(state, parameters, "symmetric")
    residual = system.residual(state, parameters)
    state.x.array[:] += system.solve(jacobian, -residual)


def solve_easy_problem(system, state, parameters, newton):
    """Solve the problem at the start value of the continuation parameter.

    If the problem is linear there and the test space is a Hilbert space, a single linear
    solve is enough and no Newton iteration is counted. Otherwise Newton starts from the
    boundary lifting.
    """
    problem = system.problem
    if problem.is_linear(parameters) and problem.test_norm.is_hilbert(parameters):
        solve_linear(system, state, parameters)
        return Outcome(True, 0, "linear")
    state.x.array[:] = system.lifting().x.array
    result = damped_newton(system, state, parameters, newton)
    return Outcome(result.converged, result.iterations, "newton")


def _copy(state):
    return state.x.array.copy()


# ---------------------------------------------------------------------- continuation
@dataclass(frozen=True)
class ContinuationSettings:
    """Parameters of the continuation.

    Attributes
    ----------
    step:
        Size of the step in the continuation parameter (its sign is chosen automatically).
    adaptive_step:
        If ``False``, the step is fixed and failures are ignored until the target value.
        If ``True``, after a failed Newton solve the iterate goes back to the last converged
        value and the step is multiplied by ``reduction_factor``; after a success the step
        returns to ``step``.
    reduction_factor:
        Factor applied to the step after a failure.
    max_reductions:
        Maximum number of consecutive reductions before giving up.
    max_attempts_at_target:
        Maximum number of Newton solves at the target value before giving up.
    decimals:
        Intermediate parameter values are rounded to this number of decimals.
    """

    step: float = 0.1
    adaptive_step: bool = True
    reduction_factor: float = 0.5
    max_reductions: int = 3
    max_attempts_at_target: int = 3
    decimals: int = 3


class Continuation:
    """Solve the easy problem and follow the continuation parameter to its target value."""

    uses_previous_solution = False

    def __init__(self, settings=ContinuationSettings(), newton=NewtonSettings()):
        self.settings = settings
        self.newton = newton

    def solve(self, system, state, initial_guess=None):
        problem = system.problem
        if problem.continuation is None:
            raise ValueError("A continuation needs a problem with a continuation parameter.")
        name = problem.continuation.name
        start = problem.continuation.start
        target = problem.parameters[name]
        settings = self.settings

        easy = solve_easy_problem(system, state, problem.parameters_with(**{name: start}), self.newton)
        iterations = easy.iterations
        path = [(start, easy.converged, easy.iterations)]
        if not easy.converged:
            return Outcome(False, iterations, "continuation", path)
        if target == start:
            return Outcome(True, iterations, "continuation", path)

        direction = 1.0 if target > start else -1.0
        step = direction * settings.step
        # Value from which the next step is taken: the last converged value (with a fixed
        # step, simply the last value tried), and the corresponding state.
        base = start
        base_state = _copy(state)
        reductions = 0
        attempts_at_target = 0

        while True:
            candidate = round(base + step, settings.decimals)
            at_target = direction * (target - candidate) <= 0
            value = target if at_target else candidate
            if at_target:
                attempts_at_target += 1

            result = damped_newton(system, state, problem.parameters_with(**{name: value}), self.newton)
            iterations += result.iterations
            path.append((value, result.converged, result.iterations))

            if result.converged:
                if at_target:
                    return Outcome(True, iterations, "continuation", path)
                base = value
                base_state[:] = state.x.array
                step = direction * settings.step
                reductions = 0
                continue

            if not settings.adaptive_step:
                if at_target:
                    return Outcome(False, iterations, "continuation", path)
                base = value  # go on from the iterate that did not converge
                continue

            state.x.array[:] = base_state
            if at_target and attempts_at_target >= settings.max_attempts_at_target:
                return Outcome(False, iterations, "continuation", path)
            reductions += 1
            if reductions > settings.max_reductions:
                return Outcome(False, iterations, "continuation", path)
            step = settings.reduction_factor * (value - base)


# -------------------------------------------------------------------- nested iteration
@dataclass(frozen=True)
class HomotopySettings:
    r"""Parameters of the Newton homotopy

    .. math:: H(x, \lambda) = \Phi(x) - (1 - \lambda)\, \Phi(x_0) = 0, \qquad \lambda: 0 \to 1.

    The initial guess :math:`x_0` solves :math:`H(\cdot, 0) = 0`, and :math:`H(\cdot, 1) = \Phi`.
    The value of :math:`\lambda` grows in steps; each step is solved by Newton from the
    solution of the previous one. After a failure the step is halved and Newton restarts from
    the last converged point; after a success in at most ``fast_convergence`` Newton steps the
    step is doubled.
    """

    min_step: float = 1e-3
    max_iterations: int = 500
    fast_convergence: int = 4


def direct_attempt(system, state, parameters, newton, max_iterations, homotopy=None):
    """Newton at the target from the current ``state`` and, if it fails and ``homotopy`` is
    given, a Newton homotopy from the same initial guess.

    Returns ``(converged, iterations, method)``. On failure ``state`` is restored to the
    last converged point of the homotopy, which is the initial guess if no step converged.
    """
    initial_residual = system.residual(state, parameters)
    can_use_homotopy = bool(np.isfinite(initial_residual).all() and np.any(initial_residual != 0))
    last_converged = _copy(state)

    lam, dlam, iterations = 0.0, 1.0, 0
    used_homotopy = False
    while lam < 1.0:
        new_lam = min(1.0, lam + dlam)
        if new_lam < 1.0:
            used_homotopy = True
            shift = (1.0 - new_lam) * initial_residual
            result = damped_newton(system, state, parameters, newton, max_iterations, shift)
        else:
            result = damped_newton(system, state, parameters, newton, max_iterations)
        iterations += result.iterations

        if result.converged:
            lam = new_lam
            last_converged[:] = state.x.array
            if homotopy is not None and result.iterations <= homotopy.fast_convergence:
                dlam = 2 * dlam
            continue

        state.x.array[:] = last_converged
        if homotopy is None or not can_use_homotopy:
            return False, iterations, "direct"
        dlam = dlam / 2
        if dlam < homotopy.min_step or iterations >= homotopy.max_iterations:
            return False, iterations, "homotopy"

    return True, iterations, "homotopy" if used_homotopy else "direct"


class Direct:
    """Newton at the target value from the boundary lifting (zero in the interior).

    Parameters
    ----------
    homotopy:
        :class:`HomotopySettings` to try a Newton homotopy from the same initial guess if
        Newton fails, or ``None``.
    """

    uses_previous_solution = False

    def __init__(self, newton=NewtonSettings(), homotopy=None):
        self.newton = newton
        self.homotopy = homotopy

    def solve(self, system, state, initial_guess=None):
        state.x.array[:] = system.lifting().x.array
        converged, iterations, method = direct_attempt(
            system, state, system.problem.parameters, self.newton, self.newton.max_iterations, self.homotopy)
        return Outcome(converged, iterations, method)


class NestedIteration:
    """Start from the solution on the previous mesh, directly at the target value.

    Parameters
    ----------
    first_mesh:
        Strategy used on the first mesh, where there is no previous solution. By default a
        :class:`Continuation` if the problem has a continuation parameter, and
        :class:`Direct` otherwise.
    fallback:
        Strategy used if the direct attempt (and the homotopy, if enabled) fails, or
        ``None`` to report the failure. With a :class:`Continuation` here this is the
        combined strategy.
    max_iterations_direct:
        Maximum number of Newton iterations of the direct attempt (and of each homotopy step).
        The default, 20, is the value of notebooks 05 and 06. The article uses 30, and the
        FEniCSx version of its scripts (``scripts/article``) 50; notebook 05 recommends 150
        for :math:`p` close to 1.
    homotopy:
        :class:`HomotopySettings` to try a Newton homotopy after a failed direct attempt, or
        ``None``.
    """

    uses_previous_solution = True

    def __init__(self, first_mesh=None, fallback=None, newton=NewtonSettings(), max_iterations_direct=20,
                 homotopy=None):
        self.first_mesh = first_mesh
        self.fallback = fallback
        self.newton = newton
        self.max_iterations_direct = max_iterations_direct
        self.homotopy = homotopy

    def solve(self, system, state, initial_guess=None):
        problem = system.problem
        if initial_guess is None:
            first_mesh = self.first_mesh
            if first_mesh is None:
                first_mesh = Continuation(newton=self.newton) if problem.continuation else Direct(self.newton)
            return first_mesh.solve(system, state)

        iterations = 0
        if initial_guess(state):
            converged, iterations, method = direct_attempt(
                system, state, problem.parameters, self.newton, self.max_iterations_direct, self.homotopy)
            if converged:
                return Outcome(True, iterations, method)
        if self.fallback is None:
            return Outcome(False, iterations, "direct")
        outcome = self.fallback.solve(system, state)
        return Outcome(outcome.converged, iterations + outcome.iterations, "fallback", outcome.path)


def combined_strategy(continuation=ContinuationSettings(), newton=NewtonSettings(), max_iterations_direct=20,
                      homotopy=None):
    """Nested iteration with a continuation from the easy problem as fallback.

    The article uses ``combined_strategy(max_iterations_direct=30)``. The FEniCSx version of its
    scripts uses 50, because one direct attempt needs 32 iterations (``scripts/article/README.md``).
    """
    return NestedIteration(
        first_mesh=Continuation(continuation, newton),
        fallback=Continuation(continuation, newton),
        newton=newton,
        max_iterations_direct=max_iterations_direct,
        homotopy=homotopy,
    )
