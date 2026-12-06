r"""Mesh refinement: uniform or adaptive, driven by the MinRes error indicators.

The element indicators are :math:`\eta_T = \|r_h\|_T^{q-1}` (see
:func:`minres_ngsolve.norms.local_indicators`). A marking rule is applied either to the
indicators themselves or to the contributions :math:`\eta_T^{q^*} = \|r_h\|_T^{q}` of the
elements, with :math:`q^* = q/(q-1)`, which add up to :math:`\eta^{q^*}`. As in the article,
the contributions are used by default. Two marking rules are available:

* :class:`DorflerMarking`: mark the elements with the largest indicators until their sum
  reaches the fraction :math:`\theta` of the sum of all indicators.
* :class:`MaximumMarking`: mark the elements whose indicator exceeds the fraction ``ratio``
  of the largest one.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DorflerMarking:
    """Dörfler (bulk) marking with parameter ``theta`` in (0, 1]."""

    theta: float = 0.5

    def mark(self, mesh, indicators):
        total = sum(indicators)
        enough = total * self.theta
        elements = sorted(mesh.Elements(), key=lambda el: indicators[el.nr], reverse=True)
        for el in mesh.Elements():
            mesh.SetRefinementFlag(el, False)
        accumulated = 0.0
        for el in elements:
            mesh.SetRefinementFlag(el, True)
            accumulated += indicators[el.nr]
            if accumulated >= enough:
                break


@dataclass(frozen=True)
class MaximumMarking:
    """Maximum marking: refine where the indicator exceeds ``ratio`` times the largest one."""

    ratio: float = 0.5

    def mark(self, mesh, indicators):
        largest = max(indicators)
        for el in mesh.Elements():
            mesh.SetRefinementFlag(el, bool(indicators[el.nr] > self.ratio * largest))


@dataclass(frozen=True)
class Uniform:
    """Refine every element."""

    adaptive = False


@dataclass(frozen=True)
class Adaptive:
    r"""Refine the elements chosen by a marking rule.

    Attributes
    ----------
    marking:
        The marking rule.
    quantity:
        ``"contributions"`` (default) to apply the rule to :math:`\eta_T^{q^*}`, or
        ``"indicators"`` to apply it to :math:`\eta_T`.
    """

    marking: object = DorflerMarking()
    quantity: str = "contributions"
    adaptive = True

    def __post_init__(self):
        if self.quantity not in ("indicators", "contributions"):
            raise ValueError(f"Unknown quantity: {self.quantity!r}")
