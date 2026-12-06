r"""Norms of the gradient in :math:`L^q`, used for the test space and for the errors.

For a function :math:`v` in a space :math:`\mathbb{V}` with homogeneous Dirichlet conditions
on a mesh :math:`\mathcal{T}^h` we use

.. math::

    \|v\|_{\mathbb{V}} = \Big( \sum_{T \in \mathcal{T}^h} \int_T |\nabla v|_\star^q \, dx \Big)^{1/q},

where the gradient is taken element by element (for a continuous function the sum is the
integral over the whole domain), and :math:`|\nabla v|_\star^q` is either the Euclidean length
:math:`|\nabla v| = (\sum_i (\partial_i v)^2)^{1/2}` raised to the power :math:`q`, or the sum
over the components, :math:`\sum_i |\partial_i v|^q`. In UFL, ``ufl.grad`` of a
Crouzeix–Raviart function is already computed element by element, and integrals over ``dx``
are sums of integrals over the elements.

MinRes needs the duality map :math:`J_{q,\mathbb{V}}` of this norm, which is the derivative of
:math:`\frac1q\|\, \bullet \,\|_{\mathbb{V}}^q`. In the Euclidean case

.. math::

    \langle J_{q,\mathbb{V}}(r), v \rangle = \sum_{T \in \mathcal{T}^h} \int_T |\nabla r|^{q-2}\,
    \nabla r \cdot \nabla v \, dx,

and in the componentwise case the integrand is
:math:`\sum_i |\partial_i r|^{q-2}\, \partial_i r \, \partial_i v`. In both cases
:math:`\|J_{q,\mathbb{V}}(r)\|_{\mathbb{V}^*} = \|r\|_{\mathbb{V}}^{q-1}`. For :math:`q = 2` both norms
coincide, the space is a Hilbert space and the duality map is the (linear) Riesz map.

If :math:`q < 2`, the factor :math:`|\nabla r|^{q-2}` is singular where the gradient vanishes.
The article then replaces every length :math:`|g|` in the nonlinear terms by the regularized
length :math:`(|g|^2 + \kappa^2)^{1/2}` with :math:`\kappa = 10^{-30}`. This module does so in
the duality map, in its derivative and also in the norm itself, so that all quantities come
from the same formula. Since
:math:`(|g|^2 + \kappa^2)^{1/2} - |g| \le \kappa`, the regularized length differs from the
exact one by at most :math:`\kappa` at every point. For :math:`q \ge 2` no regularization is
used (:math:`\kappa = 0`). On an element where the gradient is exactly zero the weight
:math:`|\nabla r|^{q-2}` then takes its limit, 1 for :math:`q = 2` and 0 for :math:`q > 2`, and
the term with :math:`|\nabla r|^{q-4}` vanishes because it is multiplied by :math:`\nabla r`.
A fixed value of :math:`\kappa` for all exponents can be given instead.

The forms take the parameters as a :class:`~minres_fenicsx.problem.ParameterConstants`, whose
constants ``kappa`` and ``zero_gradient_weight`` hold the regularization at the current
parameter values. The values of norms are computed with numerical parameter values.
"""

from dataclasses import dataclass

import numpy as np
import ufl
from dolfinx import fem


def article_regularization(q):
    """The value of :math:`\\kappa` used in the article: :math:`10^{-30}` if :math:`q < 2`, and 0 otherwise."""
    return 1e-30 if q < 2 else 0.0


def length_and_weight(g, q, kappa, zero_gradient_weight):
    """The length :math:`(|g|^2 + \\kappa^2)^{1/2}` of a vector (or scalar) :math:`g` and the weight
    :math:`(|g|^2 + \\kappa^2)^{(q-2)/2}`, as UFL expressions.

    If :math:`|g|^2 + \\kappa^2 = 0`, which only happens for :math:`\\kappa = 0` and :math:`g = 0`,
    the returned length is 1 and the weight is ``zero_gradient_weight`` (the limit of the
    weight, 1 for :math:`q = 2` and 0 for :math:`q > 2`). The length is meant to be used only
    in terms that are multiplied by :math:`g`; elsewhere the formulas are the exact ones.
    """
    squared = ufl.inner(g, g) + kappa**2
    positive = ufl.gt(squared, 0.0)
    length = ufl.conditional(positive, ufl.sqrt(squared), 1.0)
    weight = ufl.conditional(positive, length ** (q - 2), zero_gradient_weight)
    return length, weight


@dataclass(frozen=True)
class GradientNorm:
    """The norm :math:`\\|\\, \\bullet \\,\\|_{\\mathbb{V}}` above, with Euclidean or componentwise length.

    Parameters
    ----------
    exponent:
        Either a number, or the name of a problem parameter (for instance ``"p"``), so that
        the exponent follows that parameter during a continuation.
    kind:
        ``"euclidean"`` or ``"componentwise"``.
    regularization:
        The value of :math:`\\kappa` in :math:`(|g|^2 + \\kappa^2)^{1/2}`, or ``None`` (default)
        for the choice of the article, :func:`article_regularization`, evaluated at the
        current exponent.
    """

    exponent: float | str = "p"
    kind: str = "euclidean"
    regularization: float | None = None

    def __post_init__(self):
        if self.kind not in ("euclidean", "componentwise"):
            raise ValueError(f"Unknown kind of norm: {self.kind!r}")

    # ------------------------------------------------------------------ helpers
    def q(self, parameters):
        """Value of the exponent: a number for numerical ``parameters``, a constant for a
        :class:`~minres_fenicsx.problem.ParameterConstants`."""
        if isinstance(self.exponent, str):
            return parameters[self.exponent]
        return self.exponent

    def is_hilbert(self, parameters):
        """True if the norm comes from an inner product (exponent 2)."""
        return self.q(parameters) == 2

    def kappa(self, parameters):
        """The value of :math:`\\kappa` for numerical parameter values."""
        if self.regularization is None:
            return article_regularization(self.q(parameters))
        return self.regularization

    # ---------------------------------------------------------- norm and density
    def gradient_density(self, g, parameters):
        """The integrand :math:`|g|_\\star^q` for a vector field :math:`g` (a gradient), with
        numerical parameter values."""
        q = self.q(parameters)
        kappa = self.kappa(parameters)
        if self.kind == "euclidean":
            return (ufl.inner(g, g) + kappa**2) ** (q / 2)
        return sum((g[i] * g[i] + kappa**2) ** (q / 2) for i in range(g.ufl_shape[0]))

    def density(self, v, parameters):
        """The integrand whose integral is :math:`\\|v\\|^q`."""
        return self.gradient_density(ufl.grad(v), parameters)

    def value(self, v, parameters, degree=10):
        """The norm of ``v``, integrated with a quadrature rule of the given degree."""
        return self.gradient_value(ufl.grad(v), parameters, degree)

    def gradient_value(self, g, parameters, degree=10):
        """The :math:`L^q` norm of the vector field :math:`g`, for instance the gradient of
        a difference, :math:`g = \\nabla u_h - \\nabla u`. With ``degree=None`` the rule is the
        default one of FEniCSx, whose degree is estimated from the integrand."""
        q = self.q(parameters)
        dx = ufl.dx if degree is None else ufl.dx(metadata={"quadrature_degree": degree})
        integral = fem.assemble_scalar(fem.form(self.gradient_density(g, parameters) * dx))
        return float(integral) ** (1 / q)

    def element_values(self, v, mesh, parameters, degree=10):
        """For every element :math:`T`, the integral of the density over :math:`T`.

        The integrals are obtained by assembling the density against the piecewise
        constant functions, which gives one number per element (in the order of the cells
        of the mesh).
        """
        piecewise_constants = fem.functionspace(mesh, ("DG", 0))
        chi = ufl.TestFunction(piecewise_constants)
        dx = ufl.dx(metadata={"quadrature_degree": degree})
        integrals = fem.assemble_vector(fem.form(self.density(v, parameters) * chi * dx))
        return integrals.array.copy()

    # ------------------------------------------------------------- duality map
    def _length_and_weight(self, g, parameters):
        return length_and_weight(g, self.q(parameters), parameters.kappa, parameters.zero_gradient_weight)

    def duality_map(self, r, v, parameters):
        """The form :math:`\\langle J_{q,\\mathbb{V}}(r), v \\rangle`."""
        gr, gv = ufl.grad(r), ufl.grad(v)
        if self.kind == "euclidean":
            _, weight = self._length_and_weight(gr, parameters)
            return weight * ufl.inner(gr, gv) * ufl.dx
        terms = 0
        for i in range(gr.ufl_shape[0]):
            _, weight = self._length_and_weight(gr[i], parameters)
            terms += weight * gr[i] * gv[i]
        return terms * ufl.dx

    def duality_map_derivative(self, r, dr, v, parameters):
        """The form :math:`\\langle \\nabla J_{q,\\mathbb{V}}(r)\\, dr, v \\rangle`, the derivative of the duality map
        at ``r`` in the direction ``dr``."""
        q = self.q(parameters)
        gr, gdr, gv = ufl.grad(r), ufl.grad(dr), ufl.grad(v)
        if self.kind == "euclidean":
            length, weight = self._length_and_weight(gr, parameters)
            derivative = (q - 2) * length ** (q - 4) * ufl.inner(gr, gdr) * gr + weight * gdr
            return ufl.inner(derivative, gv) * ufl.dx
        terms = 0
        for i in range(gr.ufl_shape[0]):
            length, weight = self._length_and_weight(gr[i], parameters)
            # derivative of |g|^(q-2) g with respect to g, with |g| regularized
            terms += ((q - 2) * length ** (q - 4) * gr[i] * gr[i] + weight) * gdr[i] * gv[i]
        return terms * ufl.dx


def residual_dual_norm(norm, r, parameters, degree=10):
    """The dual norm of :math:`J_{q,\\mathbb{V}}(r)`, that is, :math:`\\|r\\|_{\\mathbb{V}}^{q-1}`."""
    q = norm.q(parameters)
    return norm.value(r, parameters, degree) ** (q - 1)


def local_indicators(norm, r, mesh, parameters):
    """Element indicators :math:`\\eta_T = \\|r\\|_{T}^{q-1}`.

    Here :math:`\\|r\\|_T` is the norm restricted to the element :math:`T`. They are the local
    counterpart of :func:`residual_dual_norm` and are used to mark elements for refinement.
    """
    q = norm.q(parameters)
    return np.asarray(norm.element_values(r, mesh, parameters)) ** ((q - 1) / q)
