r"""Mesh refinement: uniform or adaptive, driven by the MinRes error indicators.

The element indicators are :math:`\eta_T = \|r_h\|_T^{q-1}` (see
:func:`minres_fenicsx.norms.local_indicators`). A marking rule is applied either to the
indicators themselves or to the contributions :math:`\eta_T^{q^*} = \|r_h\|_T^{q}` of the
elements, with :math:`q^* = q/(q-1)`, which add up to :math:`\eta^{q^*}`. As in the article,
the contributions are used by default. Two marking rules are available:

* :class:`DorflerMarking`: mark the elements with the largest indicators until their sum
  reaches the fraction :math:`\theta` of the sum of all indicators.
* :class:`MaximumMarking`: mark the elements whose indicator exceeds the fraction ``ratio``
  of the largest one.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DorflerMarking:
    """Dörfler (bulk) marking with parameter ``theta`` in (0, 1]."""

    theta: float = 0.5

    def mark(self, mesh, indicators):
        """The indices of the marked cells of ``mesh``."""
        indicators = np.asarray(indicators)
        order = np.argsort(-indicators, kind="stable")
        accumulated = np.cumsum(indicators[order])
        count = int(np.searchsorted(accumulated, self.theta * indicators.sum())) + 1
        return np.sort(order[:min(count, indicators.size)])


@dataclass(frozen=True)
class MaximumMarking:
    """Maximum marking: refine where the indicator exceeds ``ratio`` times the largest one."""

    ratio: float = 0.5

    def mark(self, mesh, indicators):
        """The indices of the marked cells of ``mesh``."""
        indicators = np.asarray(indicators)
        return np.flatnonzero(indicators > self.ratio * indicators.max())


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
