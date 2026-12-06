r"""The :math:`p`-Laplacian.

.. math::

    -\operatorname{div}\big(|\nabla u|^{p-2} \nabla u\big) = f \ \text{ in } \Omega
    \quad\text{and}\quad u = g \ \text{ on } \partial\Omega,

with operator
:math:`\langle A_h(u), v\rangle = \sum_{T} \int_T |\nabla u|^{p-2}\nabla u\cdot\nabla v\,dx`
(gradients of test functions taken element by element) and data
:math:`\langle F_h, v\rangle = \int_\Omega f v\,dx`. The test space carries the norm
:math:`\|\nabla v\|_{L^p}`, and errors are measured in the same norm. For :math:`p = 2` the
problem is linear (the Poisson problem) and the test space is a Hilbert space, which makes
:math:`p` a natural continuation parameter starting at 2.
"""

import ufl
from dolfinx import mesh as dmesh
from mpi4py import MPI

from ..norms import GradientNorm, length_and_weight
from ..problem import ContinuationParameter, Problem


def unit_square_mesh(refinements=1):
    """A triangular mesh of the unit square, refined uniformly ``refinements`` times.

    The initial mesh is the unit square split along a diagonal into two triangles.
    """
    mesh = dmesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    for _ in range(refinements):
        mesh = uniform_refinement(mesh)
    return mesh


def unit_cube_mesh(refinements=1):
    """A tetrahedral mesh of the unit cube, refined uniformly ``refinements`` times."""
    mesh = dmesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    for _ in range(refinements):
        mesh = uniform_refinement(mesh)
    return mesh


def uniform_refinement(mesh):
    """The mesh obtained by refining every element of ``mesh``."""
    mesh.topology.create_entities(1)
    return dmesh.refine(mesh)[0]


class PLaplacian(Problem):
    """The :math:`p`-Laplacian with given source, boundary data and exact solution.

    Parameters
    ----------
    p:
        The exponent, :math:`1 < p < \\infty`.
    source:
        The right-hand side :math:`f`, a function of the coordinates.
    dirichlet_values:
        Boundary values :math:`g` (a function of the coordinates), or ``None`` for :math:`g = 0`.
    exact:
        The exact solution (a function of the coordinates), if known.
    norm:
        ``"euclidean"`` (default) or ``"componentwise"``: how the length of the gradient
        is measured in the norm of the test space and in the error.
    mesh:
        A function with no arguments that returns the initial mesh.
    regularization:
        The value of :math:`\\kappa` used in :math:`(|\\nabla u|^2 + \\kappa^2)^{1/2}`, or ``None``
        (default) for the choice of the article: :math:`10^{-30}` if :math:`p < 2` and no
        regularization if :math:`p \\ge 2` (see :mod:`minres_fenicsx.norms`).
    """

    def __init__(self, p, source, dirichlet_values=None, exact=None, norm="euclidean",
                 mesh=unit_square_mesh, regularization=None, name="p-Laplacian"):
        self.name = name
        self.parameters = {"p": float(p)}
        self.continuation = ContinuationParameter("p", start=2.0)
        self.test_norm = GradientNorm("p", kind=norm, regularization=regularization)
        self.trial_norm = GradientNorm("p", kind=norm, regularization=regularization)
        self.source = source
        self._dirichlet_values = dirichlet_values
        self._exact = exact
        self._mesh = mesh

    def initial_mesh(self):
        return self._mesh()

    def _length_and_weight(self, gradient, parameters):
        return length_and_weight(gradient, parameters["p"], parameters.kappa, parameters.zero_gradient_weight)

    def operator(self, u, v, parameters):
        grad_u = ufl.grad(u)
        _, weight = self._length_and_weight(grad_u, parameters)
        return ufl.inner(weight * grad_u, ufl.grad(v)) * ufl.dx

    def operator_derivative(self, u, du, v, parameters):
        p = parameters["p"]
        grad_u, grad_du = ufl.grad(u), ufl.grad(du)
        length, weight = self._length_and_weight(grad_u, parameters)
        flux_derivative = (p - 2) * length ** (p - 4) * ufl.inner(grad_u, grad_du) * grad_u + weight * grad_du
        return ufl.inner(flux_derivative, ufl.grad(v)) * ufl.dx

    def load(self, v):
        x = ufl.SpatialCoordinate(ufl.domain.extract_unique_domain(v))
        return self.source(x) * v * ufl.dx

    def dirichlet_data(self):
        return self._dirichlet_values

    def exact_solution(self):
        return self._exact

    def is_linear(self, parameters):
        return parameters["p"] == 2


def _liu_yan(p, center, sigma, name, **options):
    r"""Radial solution of Liu and Yan (2001) centred at :math:`x_0` (``center``).

    In dimension :math:`d` (the length of ``center``, 2 or 3),

    .. math::

        u(x) = \frac{p-1}{p-\sigma}\Big(\frac{1}{d-\sigma}\Big)^{1/(p-1)}
            \Big(1 - |x - x_0|^{(p-\sigma)/(p-1)}\Big)
        \quad\text{and}\quad f(x) = |x - x_0|^{-\sigma}.

    The domain is the unit square for :math:`d = 2` and the unit cube for :math:`d = 3`.
    The functions are written with arithmetic operations only, so that they accept both
    UFL coordinates and NumPy arrays.
    """
    dimension = len(center)
    constant = ((p - 1) / (p - sigma)) * (1 / (dimension - sigma)) ** (1 / (p - 1))

    def distance(x):
        return sum((x[i] - center[i]) ** 2 for i in range(dimension)) ** 0.5

    def exact(x):
        return constant * (1 - distance(x) ** ((p - sigma) / (p - 1)))

    def source(x):
        return distance(x) ** (-sigma)

    if dimension == 3:
        options.setdefault("mesh", unit_cube_mesh)
    return PLaplacian(p, source, dirichlet_values=exact, exact=exact, name=name, **options)


def liu_yan_smooth(p, sigma=0.97, dimension=2, **options):
    """Problem 1 (Case 1 of the article): smooth solution on the unit square (or cube), with
    :math:`x_0 = (-1, -1)` (or :math:`(-1, -1, -1)`)."""
    name = "Problem 1 (smooth)" if dimension == 2 else "Problem 1 (smooth, 3D)"
    return _liu_yan(p, (-1.0,) * dimension, sigma, name, **options)


def liu_yan_singular(p, sigma=0.97, dimension=2, **options):
    """Problem 2 (Case 2 of the article): :math:`x_0 = 0` is a corner of the unit square (or
    cube), where the source is singular and the solution is not smooth."""
    name = "Problem 2 (singular)" if dimension == 2 else "Problem 2 (singular, 3D)"
    return _liu_yan(p, (0.0,) * dimension, sigma, name, **options)


__all__ = ["PLaplacian", "liu_yan_singular", "liu_yan_smooth", "unit_cube_mesh", "unit_square_mesh"]
