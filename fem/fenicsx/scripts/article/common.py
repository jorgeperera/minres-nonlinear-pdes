"""Shared settings, storage and plotting for the scripts that reproduce the article.

The computations follow Section 5 of the revised version of the article: Formulation 1, the
Euclidean norm of the gradient, the regularization :math:`\\kappa = 10^{-30}` for :math:`p < 2`
and none for :math:`p \\ge 2`, Newton's tolerance :math:`10^{-10}` and the combined strategy
(nested iteration with direct attempts of at most 50 Newton iterations, and the continuation in
:math:`p` from 2 with step 0.1, halved after a failure, as fallback). The article allows 30
iterations in the direct attempts; ``README.md`` explains why these scripts allow 50.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter  # noqa: E402

from minres_fenicsx import combined_strategy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "article"
FIGURES = ROOT / "figures" / "article"

#: The strategy of the article.
STRATEGY = combined_strategy(max_iterations_direct=50)


def record(results, **settings):
    """The results of :func:`minres_fenicsx.solve` as a dictionary that can be stored."""
    return {
        **settings,
        "ndofs": results.ndofs,
        "newton_iterations": results.newton_iterations,
        "converged": results.converged,
        "method": results.method,
        "error": results.error,
        "residual_norm": results.residual_norm,
        "estimator": results.estimator,
    }


def save(name, runs):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.json"
    path.write_text(json.dumps({"runs": runs}, indent=1) + "\n")
    print("written", path)


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())["runs"]


def rates(ndofs, values, dimension):
    """Convergence rates with respect to :math:`h \\sim N^{-1/d}`."""
    h = np.asarray(ndofs, dtype=float) ** (-1.0 / dimension)
    v = np.asarray(values, dtype=float)
    return np.log(v[1:] / v[:-1]) / np.log(h[1:] / h[:-1])


def _slope_triangle(ax, x, y, below):
    """A triangle with slope -1 in the log-log plot, with its corner at (x, y)."""
    x2 = 1.5 * x
    y2 = y / 1.5
    if below:
        corners = [(x, y), (x2, y2), (x, y2)]
        label_at = (x / 1.04, np.sqrt(y * y2))
        ha = "right"
    else:
        corners = [(x, y), (x2, y2), (x2, y)]
        label_at = (x2 * 1.04, np.sqrt(y * y2))
        ha = "left"
    ax.add_patch(plt.Polygon(corners, closed=True, facecolor="white", edgecolor="black", linewidth=0.8))
    ax.text(*label_at, "1", ha=ha, va="center", fontsize=10)


def _log_ticks(axis, values):
    """Label the minor ticks 2 and 5 only if the data span at most one power of 10."""
    values = np.asarray(values, dtype=float)
    if values.max() / values.min() <= 10.0:
        axis.set_minor_locator(LogLocator(base=10, subs=(2.0, 5.0)))
        axis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False))
    else:
        axis.set_minor_formatter(NullFormatter())


def convergence_plot(run, dimension, path):
    """Error and estimator against :math:`N^{1/d}`, with a triangle of slope -1."""
    x = np.asarray(run["ndofs"], dtype=float) ** (1.0 / dimension)
    error = np.asarray(run["error"])
    estimator = np.asarray(run["estimator"])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.loglog(x, error, "o-", color="tab:blue", linewidth=1, markersize=4,
              label=r"$\|u - u_h\|_{W^{1,p}}$")
    ax.loglog(x, estimator, "s-", color="tab:red", linewidth=1, markersize=4, label=r"$\eta$")
    index = len(x) // 2
    lower = min(error[index], estimator[index])
    upper = max(error[index], estimator[index])
    _slope_triangle(ax, x[index], 0.75 * lower, below=True)
    _slope_triangle(ax, x[index], 1.35 * upper, below=False)
    _log_ticks(ax.xaxis, x)
    _log_ticks(ax.yaxis, np.concatenate([error, estimator]))
    ax.set_xlabel(rf"$N^{{1/{dimension}}}$", fontsize=14)
    ax.set_ylabel("Error and estimator", fontsize=14)
    ax.set_title(rf"$p = {run['p']:g}$")
    ax.legend()
    ax.grid(True, which="major", linewidth=0.3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05, metadata={"CreationDate": None})
    plt.close(fig)
    print("written", path)


def mesh_plot(mesh, path):
    """A two-dimensional mesh."""
    vertices = mesh.geometry.x[:, :2]
    triangles = mesh.geometry.dofmap
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.triplot(vertices[:, 0], vertices[:, 1], triangles, color="black", linewidth=0.3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
    print("written", path)


def write_table(name, header, rows):
    """A plain-text table, printed and written to ``figures/article/<name>.txt``."""
    widths = [max(len(str(item)) for item in column) for column in zip(header, *rows)]
    lines = ["  ".join(str(item).rjust(width) for item, width in zip(line, widths)) for line in [header, *rows]]
    text = "\n".join(lines) + "\n"
    print(text)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / f"{name}.txt").write_text(text)
