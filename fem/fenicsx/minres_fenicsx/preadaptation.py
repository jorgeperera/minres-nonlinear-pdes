r"""A pre-adapted initial mesh for a rough source term.

When the source :math:`f` is singular, a coarse mesh resolves it poorly, and under uniform
refinement the error estimator may converge more slowly than the error. Following the
pre-adaptation step of Millar, Muga, Rojas and Van der Zee (2022), the initial mesh is
first refined adaptively with an auxiliary problem that only involves the source. The
problem itself, including :math:`f`, is not changed; only the mesh is.

On a mesh :math:`\mathcal{T}_h`, let :math:`\mathbb{V}_h` be the Crouzeix–Raviart space with
the norm :math:`\|\nabla v\|_{L^s}` (with zero boundary values where the problem has Dirichlet
conditions) and :math:`\mathbb{G}_h` the piecewise constants. The auxiliary problem seeks
:math:`(\rho_h, f_h) \in \mathbb{V}_h \times \mathbb{G}_h` such that

.. math::

    \langle J_{s}(\rho_h), v_h\rangle + (f_h, v_h) &= (f, v_h) && \forall\, v_h \in \mathbb{V}_h, \\
    (g_h, \rho_h) - \varepsilon\,(f_h, g_h) &= 0 && \forall\, g_h \in \mathbb{G}_h,

where :math:`J_s` is the duality map of :math:`\mathbb{V}_h`. With :math:`\varepsilon = 0`,
:math:`f_h` is the piecewise constant function closest to :math:`f` in the dual norm of
:math:`\mathbb{V}_h`, and :math:`\rho_h` represents the difference :math:`f - f_h`. The small
:math:`\varepsilon > 0` makes :math:`f_h` unique without changing :math:`\rho_h` in practice.
The problem is solved by a continuation in the exponent from 2 to :math:`s` with Newton's
method and the exact Jacobian. The elements are then marked by Dörfler's rule applied to
:math:`(\int_T |\nabla \rho_h|^s)^{1/s^*}`, with :math:`s^* = s/(s-1)`, and refined. The loop
stops when the number of unknowns of the auxiliary problem reaches a given value.

For the :math:`p`-Laplacian the scripts and notebooks of this repository use :math:`s = p`,
the exponent of the norm of the test space, Dörfler's parameter 0.08 and stop once the
auxiliary problem has 1000 unknowns or more. These are the values with which the pre-adapted
mesh of Case 2 in the article was computed (``scripts/article/case2_singular.py``).

The linear systems of the auxiliary problem are solved with the same direct solver as the
MinRes system (:func:`~minres_fenicsx.system.lu_solver`, UMFPACK). The term
:math:`\varepsilon\,(f_h, g_h)` puts entries of the order of :math:`10^{-12}\,|T|` on the
diagonal of the block of :math:`f_h`, below the tolerance of :math:`2.2 \cdot 10^{-14}` with
which the LU factorization of PETSc declares a pivot zero.
"""

import basix.ufl
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc
from petsc4py import PETSc

from .newton import NewtonSettings, damped_newton
from .norms import GradientNorm
from .refinement import DorflerMarking
from .system import dirichlet_facets, lu_solver


class _ExponentConstants:
    """The exponent ``"s"`` and the regularization as UFL constants, with the interface of
    :class:`~minres_fenicsx.problem.ParameterConstants` used by the norms."""

    def __init__(self, mesh, norm):
        self.norm = norm
        self.constants = {"s": fem.Constant(mesh, 2.0)}
        self.kappa = fem.Constant(mesh, 0.0)
        self.zero_gradient_weight = fem.Constant(mesh, 0.0)

    def __getitem__(self, name):
        return self.constants[name]

    def update(self, parameters):
        s = float(parameters["s"])
        self.constants["s"].value = s
        self.kappa.value = float(self.norm.kappa(parameters))
        self.zero_gradient_weight.value = 1.0 if s == 2 else 0.0


class SourceProjection:
    """The auxiliary problem on one mesh, with the interface used by
    :func:`~minres_fenicsx.newton.damped_newton`. The exponent is the parameter ``"s"``."""

    def __init__(self, problem, mesh, epsilon=1e-12, regularization=None):
        self.problem = problem
        self.mesh = mesh
        cell = mesh.basix_cell()
        element = basix.ufl.mixed_element([basix.ufl.element("CR", cell, 1), basix.ufl.element("DG", cell, 0)])
        self.space = fem.functionspace(mesh, element)
        self.norm = GradientNorm("s", regularization=regularization)
        self.epsilon = epsilon
        self.constants = _ExponentConstants(mesh, self.norm)

        facets = dirichlet_facets(mesh, problem.dirichlet_boundary)
        fixed = fem.locate_dofs_topological(self.space.sub(0), mesh.topology.dim - 1, facets)
        self._bcs = [fem.dirichletbc(PETSc.ScalarType(0), fixed, self.space.sub(0))]
        size = self.space.dofmap.index_map.size_local * self.space.dofmap.index_map_bs
        self._free = np.full(size, True)
        self._free[fixed] = False

        self._work = fem.Function(self.space)
        rho, f_h = ufl.split(self._work)
        v, g = ufl.TestFunctions(self.space)
        residual = (
            -problem.load(v)
            + self.norm.duality_map(rho, v, self.constants)
            + f_h * v * ufl.dx
            + g * rho * ufl.dx
            - self.epsilon * f_h * g * ufl.dx
        )
        self._residual = fem.form(residual)
        self._jacobian = fem.form(ufl.derivative(residual, self._work, ufl.TrialFunction(self.space)))
        self._matrix = petsc.create_matrix(self._jacobian)
        self.linear_solver = lu_solver(mesh.comm)

    @property
    def ndofs(self):
        """Number of unknowns of the auxiliary problem."""
        return int(self._free.size)

    def new_state(self):
        return fem.Function(self.space)

    def _load(self, state, parameters):
        self.constants.update(parameters)
        self._work.x.array[:] = state.x.array

    def residual(self, state, parameters):
        self._load(state, parameters)
        return fem.assemble_vector(self._residual).array.copy()

    def jacobian(self, state, parameters, kind="exact"):
        self._load(state, parameters)
        self._matrix.zeroEntries()
        petsc.assemble_matrix(self._matrix, self._jacobian, bcs=self._bcs)
        self._matrix.assemble()
        return self._matrix

    def solve(self, jacobian, rhs):
        right = jacobian.createVecRight()
        right.array[:] = np.where(self._free, rhs, 0.0)
        solution = jacobian.createVecLeft()
        self.linear_solver.setOperators(jacobian)
        self.linear_solver.solve(right, solution)
        values = solution.array.copy()
        if not np.isfinite(values).all():
            raise ArithmeticError("The linear solve produced values that are not finite.")
        return values

    def free_norm(self, vector):
        return float(np.linalg.norm(vector[self._free]))

    def indicators(self, state, parameters):
        r""":math:`(\int_T |\nabla \rho_h|^s)^{1/s^*}` for every element :math:`T`."""
        s = parameters["s"]
        rho, _ = ufl.split(state)
        values = self.norm.element_values(rho, self.mesh, parameters)
        return np.asarray(values) ** ((s - 1) / s)


def preadapt_mesh(problem, mesh, exponent, theta=0.08, max_ndofs=1000, max_refinements=20, step=0.1,
                  newton=NewtonSettings(jacobian="exact")):
    """Refine ``mesh`` for the source of ``problem`` and return the refined mesh.

    Parameters
    ----------
    problem:
        A problem with a ``load`` (the source) and a ``dirichlet_boundary``.
    mesh:
        The initial mesh. DOLFINx creates a new mesh at each refinement, so the result is
        returned and ``mesh`` is left unchanged.
    exponent:
        The exponent :math:`s` of the auxiliary problem.
    theta:
        Parameter of the Dörfler marking.
    max_ndofs:
        The loop stops on the first mesh where the space of the auxiliary problem has this
        number of unknowns or more.
    max_refinements:
        Maximum number of refinements.
    step:
        Approximate step of the continuation in the exponent from 2 to :math:`s`.
    newton:
        Settings of Newton's method.
    """
    from .solver import refine

    marking = DorflerMarking(theta)
    values = np.linspace(2.0, exponent, int(round(abs(exponent - 2.0) / step)) + 1)
    for _ in range(max_refinements):
        projection = SourceProjection(problem, mesh, regularization=problem.test_norm.kappa(problem.parameters))
        if projection.ndofs >= max_ndofs:
            break
        state = projection.new_state()
        for value in values:
            result = damped_newton(projection, state, {"s": float(value)}, newton)
            if not result.converged:
                raise RuntimeError(f"The auxiliary problem did not converge for s = {value:g}.")
        mesh = refine(mesh, marking.mark(mesh, projection.indicators(state, {"s": float(exponent)})))
    return mesh
