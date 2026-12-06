"""Tables, convergence rates and figures used by the notebooks.

Matplotlib is imported only by the functions that draw, so that the solver itself does not
depend on it.
"""

import math


def rates(errors):
    r"""Convergence rates with respect to the mesh size under uniform refinement.

    Each uniform refinement halves the mesh size :math:`h`, so the rate between two
    consecutive meshes is :math:`\log_2(e_{k-1} / e_k)`. The first mesh has no rate
    (``None``).
    """
    return [None] + [math.log2(e0 / e1) for e0, e1 in zip(errors, errors[1:])]


def print_table(columns, formats=None):
    """Print a table given as a dictionary ``{header: list of values}``.

    ``formats`` maps headers to format specifications (for instance ``".3e"``); values equal
    to ``None`` are left blank.
    """
    formats = formats or {}
    headers = list(columns)
    rows = list(zip(*columns.values()))

    def text(header, value):
        if value is None:
            return ""
        return format(value, formats.get(header, ""))

    cells = [[text(h, v) for h, v in zip(headers, row)] for row in rows]
    widths = [max([len(h)] + [len(row[i]) for row in cells]) for i, h in enumerate(headers)]
    print("  ".join(h.rjust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(c.rjust(w) for c, w in zip(row, widths)))


def slope_triangle(ax, x, y, slope, size=0.25):
    """Draw a slope triangle on log-log axes for a negative ``slope``.

    The hypotenuse goes from ``(x, y)`` to the right, spanning the factor ``10**size`` in
    ``x``, with the given slope; the two legs are below it.
    """
    x1 = x * 10**size
    y1 = y * 10 ** (slope * size)
    ax.fill([x, x1, x, x], [y, y1, y1, y], facecolor="white", edgecolor="black", linewidth=0.8, zorder=3)
    ax.text(x * 10 ** (-0.02), math.sqrt(y * y1), f"{abs(slope):g}", ha="right", va="center")
    ax.text(math.sqrt(x * x1), y1 * 10 ** (-0.03), "1", ha="center", va="top")
    bottom, top = ax.get_ylim()
    ax.set_ylim(min(bottom, y1 * 10 ** (-0.15)), top)


def convergence_plot(ax, ndofs, error, estimator, title=None, dimension=2, slope=-1.0):
    r"""Error and estimator against :math:`N^{1/d}`, with :math:`N` the number of degrees of
    freedom, and a slope triangle placed under the curves at the second-to-last mesh."""
    x = [n ** (1 / dimension) for n in ndofs]
    ax.loglog(x, error, "r--o", linewidth=1, label=r"$\|\nabla(u - u_h)\|_{L^p}$")
    ax.loglog(x, estimator, "g--^", linewidth=1, label=r"$\eta$")
    k = len(x) - 2
    slope_triangle(ax, x[k], 0.75 * min(error[k], estimator[k]), slope, size=0.15)
    if len(x) <= 8:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{value:.3g}" for value in x])
        ax.xaxis.set_minor_formatter("")
    ax.set_xlabel(r"$N^{1/%d}$" % dimension)
    ax.set_ylabel("error and estimator")
    if title:
        ax.set_title(title)
    ax.legend()
