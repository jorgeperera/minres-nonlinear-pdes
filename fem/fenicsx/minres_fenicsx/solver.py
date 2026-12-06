r"""The loop over meshes.

On every mesh the solver

1. builds the mixed system (:class:`~minres_fenicsx.system.MinResSystem`),
2. solves it with the chosen strategy (a linear problem is solved directly),
3. computes the error (if the exact solution is known) and the error estimator, and
4. refines the mesh, uniformly or adaptively.

The results are collected in a :class:`Results` object, one entry per mesh.
"""

from dataclasses import dataclass, field

import basix.ufl
import numpy as np
import ufl
from dolfinx import fem, mesh as dmesh

from .formulations import CrouzeixRaviartFormulation
from .norms import local_indicators, residual_dual_norm
from .refinement import Uniform
from .strategies import NestedIteration, Outcome, combined_strategy, solve_linear
from .system import MinResSystem
from .transfer import SolutionTransfer


@dataclass
class Results:
    """Results per mesh. Every list has one entry per computed mesh."""

    ndofs: list = field(default_factory=list)
    newton_iterations: list = field(default_factory=list)
    converged: list = field(default_factory=list)
    method: list = field(default_factory=list)
    #: Error :math:`\|u - u_h\|` in the trial norm (``None`` if the exact solution is unknown).
    error: list = field(default_factory=list)
    #: :math:`\|r_h\|` in the test norm.
    residual_norm: list = field(default_factory=list)
    #: Error estimator :math:`\|r_h\|^{q-1}`, the discrete dual norm of the residual.
    estimator: list = field(default_factory=list)
    #: Continuation path on each mesh (empty if no continuation was used).
    path: list = field(default_factory=list)
    #: Mesh and solution :math:`(r_h, u_h)` on the last mesh.
    mesh: object = None
    solution: object = None

    def total_iterations(self):
        return sum(self.newton_iterations)


def compute_error(problem, u_h, mesh, degree=8, quadrature_degree=10):
    r"""The error :math:`\|u - u_h\|` in the trial norm of the problem.

    The exact solution is first interpolated into continuous piecewise polynomials of high
    degree (``degree``), so that its gradient is that of a finite element function; the
    interpolation error is far below the discretization error of linear elements.
    """
    exact = problem.exact_solution()
    if exact is None:
        return None
    element = basix.ufl.element("Lagrange", mesh.basix_cell(), degree)
    space = fem.functionspace(mesh, element)
    interpolant = fem.Function(space)
    expression = fem.Expression(exact(ufl.SpatialCoordinate(mesh)), space.element.interpolation_points)
    interpolant.interpolate(expression)
    gradient_error = ufl.grad(u_h) - ufl.grad(interpolant)
    return problem.trial_norm.gradient_value(gradient_error, problem.parameters, quadrature_degree)


def refine(mesh, marked_cells=None):
    """Refine all the elements of ``mesh`` (if ``marked_cells`` is ``None``) or the marked ones."""
    mesh.topology.create_entities(1)
    edges = None
    if marked_cells is not None:
        edges = dmesh.compute_incident_entities(mesh.topology, np.asarray(marked_cells, dtype=np.int32),
                                                mesh.topology.dim, 1)
    return dmesh.refine(mesh, edges)[0]


def solve(problem, strategy=None, formulation=None, refinement=Uniform(), max_meshes=5, max_ndofs=200_000,
          verbose=False):
    """Solve ``problem`` on a sequence of meshes.

    Parameters
    ----------
    problem:
        A :class:`~minres_fenicsx.problem.Problem`.
    strategy:
        How the nonlinear system is solved on each mesh (see :mod:`minres_fenicsx.strategies`).
        By default, the combined strategy if the problem has a continuation parameter, and
        nested iteration (with Newton from the boundary lifting on the first mesh) otherwise.
    formulation:
        The discrete spaces (Formulation 1 by default).
    refinement:
        :class:`~minres_fenicsx.refinement.Uniform` or
        :class:`~minres_fenicsx.refinement.Adaptive`.
    max_meshes:
        Maximum number of meshes.
    max_ndofs:
        No mesh with this number of degrees of freedom or more is computed.
    verbose:
        Print one line per mesh.
    """
    if strategy is None:
        strategy = combined_strategy() if problem.continuation else NestedIteration()
    formulation = formulation if formulation is not None else CrouzeixRaviartFormulation()
    mesh = problem.initial_mesh()
    transfer = SolutionTransfer() if strategy.uses_previous_solution else None
    results = Results()
    target = problem.parameters
    linear = problem.is_linear(target) and problem.test_norm.is_hilbert(target)

    for mesh_number in range(max_meshes):
        system = MinResSystem(problem, formulation, mesh)
        if system.ndofs >= max_ndofs:
            break
        state = system.new_state()
        initial_guess = transfer.initial_guess(system) if transfer is not None and mesh_number > 0 else None

        if linear:
            solve_linear(system, state, target)
            outcome = Outcome(True, 0, "linear")
        else:
            outcome = strategy.solve(system, state, initial_guess)

        r_h, u_h = ufl.split(state)
        results.ndofs.append(system.ndofs)
        results.newton_iterations.append(outcome.iterations)
        results.converged.append(outcome.converged)
        results.method.append(outcome.method)
        results.path.append(outcome.path)
        results.error.append(compute_error(problem, u_h, mesh))
        results.residual_norm.append(problem.test_norm.value(r_h, target))
        results.estimator.append(residual_dual_norm(problem.test_norm, r_h, target))
        results.mesh, results.solution = mesh, state

        if verbose:
            error = results.error[-1]
            error_text = f"error {error:.4e}" if error is not None else ""
            print(f"mesh {mesh_number}: {system.ndofs} dofs, {outcome.iterations} Newton iterations "
                  f"({outcome.method}), estimator {results.estimator[-1]:.4e} {error_text}")

        if not outcome.converged or mesh_number == max_meshes - 1:
            break

        marked = None
        if refinement.adaptive:
            if refinement.quantity == "contributions":
                values = problem.test_norm.element_values(r_h, mesh, target)
            else:
                values = local_indicators(problem.test_norm, r_h, mesh, target)
            marked = refinement.marking.mark(mesh, values)
        if transfer is not None:
            transfer.save(state)
        mesh = refine(mesh, marked)

    return results
