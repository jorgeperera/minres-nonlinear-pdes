r"""Discrete spaces of a MinRes formulation.

A formulation fixes the discrete trial space :math:`\mathbb{U}_h` and the discrete test space
:math:`\mathbb{V}_h`. The unknowns of the mixed system are
:math:`(r_h, u_h) \in \mathbb{V}_h \times \mathbb{U}_h`, so
the mixed element is built with the test space first.
"""

import basix.ufl
from dolfinx import fem


class CrouzeixRaviartFormulation:
    r"""Formulation 1: conforming :math:`\mathbb{P}_1` trial space, Crouzeix–Raviart test space.

    * :math:`\mathbb{U}_h`: continuous piecewise linear functions (``"Lagrange"``, degree 1).
    * :math:`\mathbb{V}_h`: Crouzeix–Raviart functions, piecewise linear and continuous at the
      midpoints of the edges (``"CR"``, degree 1).

    Both carry Dirichlet conditions on the boundary parts given by the problem: the values
    of :math:`u_h` there are the boundary data, and :math:`r_h` vanishes there. The gradient
    of a Crouzeix–Raviart function is computed element by element.
    """

    name = "Formulation 1 (CG / CR)"

    def space(self, mesh):
        cell = mesh.basix_cell()
        test_element = basix.ufl.element("CR", cell, 1)
        trial_element = basix.ufl.element("Lagrange", cell, 1)
        return fem.functionspace(mesh, basix.ufl.mixed_element([test_element, trial_element]))
