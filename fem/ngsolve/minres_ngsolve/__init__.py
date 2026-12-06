"""Residual minimization in discrete dual norms for linear and nonlinear PDEs, with NGSolve.

The solver is split into two layers.

* The problem layer (:mod:`minres_ngsolve.problem`, :mod:`minres_ngsolve.problems`,
  :mod:`minres_ngsolve.norms`) gathers everything that is specific to a PDE: the operator,
  the norm of the test space and its duality map, the data, the initial mesh and, optionally,
  a continuation parameter.
* The algorithm layer (:mod:`minres_ngsolve.system`, :mod:`minres_ngsolve.newton`,
  :mod:`minres_ngsolve.strategies`, :mod:`minres_ngsolve.transfer`,
  :mod:`minres_ngsolve.refinement`, :mod:`minres_ngsolve.preadaptation`,
  :mod:`minres_ngsolve.solver`) assembles and solves the
  mixed system, estimates the error and refines the mesh. It only uses the interface of the
  problem layer.

Typical use::

    from minres_ngsolve import solve, problems
    results = solve(problems.liu_yan_smooth(p=1.5), max_meshes=5)
"""

from . import problems
from .formulations import CrouzeixRaviartFormulation
from .newton import NewtonResult, NewtonSettings, damped_newton
from .norms import (
    GradientNorm,
    article_regularization,
    local_indicators,
    residual_dual_norm,
)
from .preadaptation import SourceProjection, preadapt_mesh
from .problem import ContinuationParameter, Problem
from .refinement import Adaptive, DorflerMarking, MaximumMarking, Uniform
from .solver import Results, compute_error, solve
from .strategies import (
    Continuation,
    ContinuationSettings,
    Direct,
    HomotopySettings,
    NestedIteration,
    Outcome,
    combined_strategy,
)
from .system import MinResSystem
from .transfer import SolutionTransfer

__version__ = "1.0.0"

__all__ = [
    "Adaptive",
    "Continuation",
    "ContinuationParameter",
    "ContinuationSettings",
    "CrouzeixRaviartFormulation",
    "Direct",
    "DorflerMarking",
    "GradientNorm",
    "article_regularization",
    "HomotopySettings",
    "MaximumMarking",
    "MinResSystem",
    "NestedIteration",
    "NewtonResult",
    "NewtonSettings",
    "Outcome",
    "Problem",
    "Results",
    "SolutionTransfer",
    "SourceProjection",
    "Uniform",
    "combined_strategy",
    "compute_error",
    "damped_newton",
    "local_indicators",
    "preadapt_mesh",
    "problems",
    "residual_dual_norm",
    "solve",
]
