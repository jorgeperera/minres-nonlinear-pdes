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
"""

import ngsolve as ngs
import numpy as np

from .newton import NewtonSettings, damped_newton
from .norms import GradientNorm
from .refinement import DorflerMarking


class SourceProjection:
    """The auxiliary problem on one mesh, with the interface used by
    :func:`~minres_ngsolve.newton.damped_newton`. The exponent is the parameter ``"s"``."""

    def __init__(self, problem, mesh, epsilon=1e-12, regularization=None):
        self.problem = problem
        self.mesh = mesh
        test_space = ngs.FESpace("nonconforming", mesh, order=1, dirichlet=problem.dirichlet)
        self.space = test_space * ngs.L2(mesh, order=0)
        self.free_dofs = self.space.FreeDofs()
        self._free = np.array(self.free_dofs, dtype=bool)
        self.norm = GradientNorm("s", regularization=regularization)
        self.epsilon = epsilon
        self._forms = {}

    def new_state(self):
        return ngs.GridFunction(self.space)

    def _form(self, parameters):
        key = parameters["s"]
        if key not in self._forms:
            rho, f_h = self.space.TrialFunction()
            v, g = self.space.TestFunction()
            form = ngs.BilinearForm(self.space)
            form += (
                (-1) * self.problem.load(v)
                + self.norm.duality_map(rho, v, parameters)
                + f_h * v * ngs.dx
                + g * rho * ngs.dx
                - self.epsilon * f_h * g * ngs.dx
            )
            self._forms = {key: form}
        return self._forms[key]

    def residual(self, state, parameters):
        vector = state.vec.CreateVector()
        self._form(parameters).Apply(state.vec, vector)
        return vector

    def jacobian(self, state, parameters, kind="exact"):
        form = self._form(parameters)
        form.AssembleLinearization(state.vec)
        return form

    def solve(self, jacobian, rhs):
        solution = rhs.CreateVector()
        solution.data = jacobian.mat.Inverse(self.free_dofs) * rhs
        return solution

    def free_norm(self, vector):
        return float(np.linalg.norm(vector.FV().NumPy()[self._free]))

    def indicators(self, state, parameters):
        r""":math:`(\int_T |\nabla \rho_h|^s)^{1/s^*}` for every element :math:`T`."""
        s = parameters["s"]
        values = self.norm.element_values(state.components[0], self.mesh, parameters)
        return np.asarray(values) ** ((s - 1) / s)


def preadapt_mesh(problem, mesh, exponent, theta=0.08, max_ndofs=1000, max_refinements=20, step=0.1,
                  newton=NewtonSettings(jacobian="exact")):
    """Refine ``mesh`` in place for the source of ``problem`` and return it.

    Parameters
    ----------
    problem:
        A problem with a ``load`` (the source) and Dirichlet boundary parts ``dirichlet``.
    mesh:
        The initial mesh, which is refined in place.
    exponent:
        The exponent :math:`s` of the auxiliary problem.
    theta:
        Parameter of the Dörfler marking.
    max_ndofs:
        The loop stops on the first mesh where the space of the auxiliary problem has this
        number of unknowns or more, as given by NGSolve's ``ndof`` (which also counts the
        Crouzeix–Raviart unknowns of edges of coarser meshes that take no part).
    max_refinements:
        Maximum number of refinements.
    step:
        Approximate step of the continuation in the exponent from 2 to :math:`s`.
    newton:
        Settings of Newton's method.
    """
    marking = DorflerMarking(theta)
    values = np.linspace(2.0, exponent, int(round(abs(exponent - 2.0) / step)) + 1)
    with ngs.TaskManager():
        for _ in range(max_refinements):
            projection = SourceProjection(problem, mesh, regularization=problem.test_norm.kappa(problem.parameters))
            if projection.space.ndof >= max_ndofs:
                break
            state = projection.new_state()
            state.vec[:] = 0.0
            for value in values:
                result = damped_newton(projection, state, {"s": float(value)}, newton)
                if not result.converged:
                    raise RuntimeError(f"The auxiliary problem did not converge for s = {value:g}.")
            marking.mark(mesh, projection.indicators(state, {"s": float(exponent)}))
            mesh.Refine()
    return mesh
