r"""The problem layer: everything that is specific to one PDE.

MinRes looks for :math:`u_h \in \mathbb{U}_h` that minimizes the dual norm of the residual
:math:`F_h - A_h(u_h)` on a discrete test space :math:`\mathbb{V}_h`. Here :math:`A_h` is the
operator of the PDE and :math:`F_h` its data. The algorithm layer (assembly of the
mixed system, Newton's method, strategies, estimator and refinement) only uses the methods
of :class:`Problem` below, so a new PDE only needs a new subclass.

Forms are written in UFL and returned as integrals (``... * ufl.dx``), so that
each problem chooses its own integration domains and quadrature. The arguments ``u``, ``du``,
``v``, ``r``, ``dr`` may be trial functions, test functions or components of a
:class:`dolfinx.fem.Function`; the expressions must be linear in ``du``, ``dr`` and ``v``.

Parameters such as the exponent :math:`p` of the :math:`p`-Laplacian are given as a
dictionary of numbers, :attr:`Problem.parameters`. Inside the forms they appear as
:class:`dolfinx.fem.Constant` objects (see :class:`ParameterConstants`), because FEniCSx
compiles every form: with constants, a form is compiled once and a continuation only changes
the values of the constants. The data (source and boundary values) are always those of the
target problem.

Data that depend on the position are written as functions of the coordinates ``x``, where
``x[i]`` is the :math:`i`-th coordinate, using arithmetic operations only. The same function
then gives a UFL expression for ``x = ufl.SpatialCoordinate(mesh)``, and an array of values
when ``x`` is a NumPy array of points of shape ``(3, number of points)``, as in
:meth:`dolfinx.fem.Function.interpolate`.
"""

from dataclasses import dataclass

import numpy as np
from dolfinx import fem


@dataclass(frozen=True)
class ContinuationParameter:
    """A parameter along which a hard problem can be reached from an easy one.

    Attributes
    ----------
    name:
        Key of the parameter in ``Problem.parameters``.
    start:
        Value of the parameter for which the problem is easy to solve, typically linear
        (``2.0`` for the exponent of the :math:`p`-Laplacian).
    """

    name: str
    start: float


class ParameterConstants:
    """The parameters of a problem as UFL constants on one mesh.

    ``constants[name]`` is the constant of the parameter ``name``. Two more constants describe
    the regularization of the norm of the test space at the current parameter values (see
    :mod:`minres_fenicsx.norms`): :attr:`kappa`, the value of :math:`\\kappa`, and
    :attr:`zero_gradient_weight`, the value taken by :math:`|\\nabla v|^{q-2}` where the
    gradient vanishes and :math:`\\kappa = 0`.
    """

    def __init__(self, mesh, problem):
        self.problem = problem
        self.constants = {name: fem.Constant(mesh, float(value)) for name, value in problem.parameters.items()}
        self.kappa = fem.Constant(mesh, 0.0)
        self.zero_gradient_weight = fem.Constant(mesh, 0.0)
        self.values = None
        self.update(problem.parameters)

    def __getitem__(self, name):
        return self.constants[name]

    def update(self, parameters):
        """Set the constants to the given parameter values."""
        if parameters == self.values:
            return
        self.values = dict(parameters)
        for name, value in parameters.items():
            self.constants[name].value = float(value)
        norm = self.problem.test_norm
        self.kappa.value = float(norm.kappa(parameters))
        self.zero_gradient_weight.value = 1.0 if norm.q(parameters) == 2 else 0.0


class Problem:
    """Interface of a PDE problem for MinRes.

    Subclasses must set :attr:`parameters`, :attr:`test_norm` and :attr:`trial_norm`, and
    implement :meth:`initial_mesh`, :meth:`operator`, :meth:`operator_derivative` and
    :meth:`load`. The other methods have defaults.

    In the methods that build forms, ``parameters`` is a :class:`ParameterConstants`, so
    ``parameters["p"]`` is a UFL constant.
    """

    #: Values of the parameters of the target problem, for instance ``{"p": 3.0}``
    #: (an empty dictionary if the problem has no parameters).
    parameters: dict
    #: Norm of the test space (a :class:`~minres_fenicsx.norms.GradientNorm`).
    test_norm = None
    #: Norm in which errors are measured.
    trial_norm = None
    #: Parameter used by the continuation strategies, or ``None``.
    continuation: ContinuationParameter | None = None

    # ---------------------------------------------------------------- geometry
    def initial_mesh(self):
        """The first mesh of the computation (a :class:`dolfinx.mesh.Mesh`)."""
        raise NotImplementedError

    def dirichlet_boundary(self, x):
        """For points ``x`` of shape ``(3, n)``, ``True`` where Dirichlet conditions are imposed.

        By default the whole boundary.
        """
        return np.full(x.shape[1], True)

    # -------------------------------------------------------- operator and data
    def operator(self, u, v, parameters):
        """The form :math:`\\langle A_h(u), v \\rangle`."""
        raise NotImplementedError

    def operator_derivative(self, u, du, v, parameters):
        """The form :math:`\\langle \\nabla A_h(u)\\, du, v \\rangle`, where :math:`\\nabla A_h(u)\\, du` is the
        derivative of :math:`A_h` at ``u`` in the direction ``du``."""
        raise NotImplementedError

    def load(self, v):
        """The form :math:`\\langle F_h, v \\rangle`."""
        raise NotImplementedError

    def dirichlet_data(self):
        """Boundary values of :math:`u` (a function of the coordinates), or ``None`` for zero."""
        return None

    def exact_solution(self):
        """The exact solution (a function of the coordinates), if it is known (used only to
        compute errors)."""
        return None

    def is_linear(self, parameters):
        """True if :math:`A_h` is linear for these parameter values."""
        return False

    # ----------------------------------------------------------------- helpers
    def parameters_with(self, **values):
        """A copy of :attr:`parameters` with some values replaced."""
        updated = dict(self.parameters)
        updated.update(values)
        return updated
