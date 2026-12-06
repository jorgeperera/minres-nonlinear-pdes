r"""Discrete spaces of a MinRes formulation.

A formulation fixes the discrete trial space :math:`\mathbb{U}_h` and the discrete test space
:math:`\mathbb{V}_h`. The unknowns of the mixed system are
:math:`(r_h, u_h) \in \mathbb{V}_h \times \mathbb{U}_h`, so
the product space is built with the test space first.
"""

import ngsolve as ngs


class CrouzeixRaviartFormulation:
    r"""Formulation 1: conforming :math:`\mathbb{P}_1` trial space, Crouzeix–Raviart test space.

    * :math:`\mathbb{U}_h`: continuous piecewise linear functions (``H1``, order 1).
    * :math:`\mathbb{V}_h`: Crouzeix–Raviart functions, piecewise linear and continuous at the
      midpoints of the edges (``nonconforming``, order 1).

    Both carry Dirichlet conditions on the boundary parts given by the problem: the values
    of :math:`u_h` there are the boundary data, and :math:`r_h` vanishes there. The gradient
    of a Crouzeix–Raviart function is computed element by element.
    """

    name = "Formulation 1 (CG / CR)"

    def space(self, mesh, dirichlet=".*"):
        test_space = ngs.FESpace("nonconforming", mesh, order=1, dirichlet=dirichlet)
        trial_space = ngs.H1(mesh, order=1, dirichlet=dirichlet)
        return test_space * trial_space
