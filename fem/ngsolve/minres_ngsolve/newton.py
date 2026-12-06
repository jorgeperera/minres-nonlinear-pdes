r"""Damped Newton's method for the mixed system :math:`\Phi(x) = 0`.

Each iteration computes the Newton direction :math:`\delta x = -\Phi'(x)^{-1} \Phi(x)` and then
looks for a step length :math:`t \in \{1, \beta, \beta^2, \dots\}` that reduces the residual
enough (Armijo condition on the residual norm):

.. math::

    \|\Phi(x + t\,\delta x)\| \le (1 - c\,t)\, \|\Phi(x)\|.

The norm is the Euclidean norm of the residual vector restricted to the free degrees of
freedom. The iteration stops when this norm is below the tolerance, when it stops changing
(stagnation), or after the maximum number of iterations.

Counting iterations: the number of iterations is the number of Newton steps, that is, of
linear systems solved with the Jacobian. The last pass through the loop, in which the residual
is found to be below the tolerance and no linear system is solved, is not counted, so a Newton
solve that converges after :math:`k` updates reports :math:`k` iterations, as in the article.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class NewtonSettings:
    """Parameters of the damped Newton method.

    Attributes
    ----------
    tolerance:
        The iteration stops when the residual norm is below this value.
    max_iterations:
        Maximum number of iterations.
    jacobian:
        ``"symmetric"`` (without the second derivative of the operator) or ``"exact"``.
        See :mod:`minres_ngsolve.system`.
    sufficient_decrease:
        The constant :math:`c` of the Armijo condition.
    backtracking:
        The factor :math:`\\beta` by which the step length is reduced.
    min_step_length:
        If the step length falls below this value, the line search has failed.
    """

    tolerance: float = 1e-10
    max_iterations: int = 500
    jacobian: str = "symmetric"
    sufficient_decrease: float = 1e-4
    backtracking: float = 0.5
    min_step_length: float = 1e-16


@dataclass
class NewtonResult:
    """Outcome of a Newton solve."""

    converged: bool
    residual_norm: float
    iterations: int
    #: Residual norm at the beginning of every iteration.
    history: list = field(default_factory=list)


def damped_newton(system, state, parameters, settings=NewtonSettings(), max_iterations=None, shift=None):
    """Solve :math:`\\Phi(x) - s = 0` by damped Newton, starting from (and overwriting) ``state``.

    Parameters
    ----------
    system:
        A :class:`~minres_ngsolve.system.MinResSystem`.
    state:
        Grid function with the initial guess; it contains the last iterate on return.
    parameters:
        Parameter values of the problem (for instance ``{"p": 1.5}``).
    settings:
        A :class:`NewtonSettings`.
    max_iterations:
        Overrides ``settings.max_iterations``.
    shift:
        A vector :math:`s` subtracted from the residual (used by the Newton homotopy), or
        ``None``.
    """
    if max_iterations is None:
        max_iterations = settings.max_iterations

    def shifted_residual(x):
        vector = system.residual(x, parameters)
        if shift is not None:
            vector.data -= shift
        return vector

    residual = shifted_residual(state)
    norm = system.free_norm(residual)
    previous_norm = None
    history = []
    iterations = 0

    while iterations < max_iterations:
        iterations += 1
        history.append(norm)
        if norm < settings.tolerance:
            iterations -= 1  # this pass only checks the residual; it is not a Newton step
            break

        try:
            jacobian = system.jacobian(state, parameters, settings.jacobian)
            residual.data *= -1
            direction = system.solve(jacobian, residual)
        except Exception:  # for instance, a singular matrix
            return NewtonResult(False, np.inf, iterations, history)

        # Backtracking line search on the residual norm.
        step_length = 1.0
        while True:
            candidate = system.new_state()
            candidate.vec.data = state.vec + step_length * direction
            candidate_residual = shifted_residual(candidate)
            candidate_norm = system.free_norm(candidate_residual)
            if candidate_norm <= (1.0 - settings.sufficient_decrease * step_length) * norm:
                break
            step_length *= settings.backtracking
            if step_length < settings.min_step_length:
                return NewtonResult(False, norm, iterations, history)

        state.vec.data += step_length * direction
        residual, norm = candidate_residual, candidate_norm

        stagnation = previous_norm is not None and abs(previous_norm - norm) < 1e-16 * norm
        if stagnation:
            break
        previous_norm = norm

    converged = bool(np.isfinite(norm) and norm <= settings.tolerance)
    return NewtonResult(converged, norm, iterations, history)
