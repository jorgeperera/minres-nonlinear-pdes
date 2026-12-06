"""The solver works for problems other than the p-Laplacian.

Two small problems are written here with the interface of :class:`minres_ngsolve.Problem`:

* a semilinear problem, -Δu + u³ = f, with a Hilbert test space (nonlinear operator,
  linear duality map), and
* the Poisson problem with the norm of the gradient in L³ on the test space (linear
  operator, nonlinear duality map).

Both have the exact solution u = sin(πx) sin(πy). The tests check that Newton converges on
every mesh and that the error decreases when the mesh is refined.
"""

import math

import ngsolve as ngs

from minres_ngsolve import GradientNorm, Problem, problems, solve

EXACT = ngs.sin(math.pi * ngs.x) * ngs.sin(math.pi * ngs.y)
LAPLACIAN_OF_EXACT = -2 * math.pi**2 * EXACT


class Semilinear(Problem):
    """-Δu + u³ = f with homogeneous Dirichlet conditions, test norm ‖∇v‖_{L²}."""

    def __init__(self):
        self.parameters = {}
        self.test_norm = GradientNorm(exponent=2)
        self.trial_norm = GradientNorm(exponent=2)

    def initial_mesh(self):
        return problems.unit_square_mesh()

    def operator(self, u, v, parameters):
        return (ngs.grad(u) * ngs.grad(v) + u**3 * v) * ngs.dx

    def operator_derivative(self, u, du, v, parameters):
        return (ngs.grad(du) * ngs.grad(v) + 3 * u**2 * du * v) * ngs.dx

    def load(self, v):
        return (-LAPLACIAN_OF_EXACT + EXACT**3) * v * ngs.dx(bonus_intorder=4)

    def exact_solution(self):
        return EXACT


class PoissonWithBanachTestNorm(Problem):
    """-Δu = f with homogeneous Dirichlet conditions, test norm ‖∇v‖_{L³}."""

    def __init__(self):
        self.parameters = {}
        # Newton's method starts from r_h = 0, where the derivative of the duality map of an
        # exponent above 2 vanishes unless the length of the gradient is regularized.
        self.test_norm = GradientNorm(exponent=3, regularization=1e-12)
        self.trial_norm = GradientNorm(exponent=2)

    def initial_mesh(self):
        return problems.unit_square_mesh()

    def operator(self, u, v, parameters):
        return ngs.grad(u) * ngs.grad(v) * ngs.dx

    def operator_derivative(self, u, du, v, parameters):
        return ngs.grad(du) * ngs.grad(v) * ngs.dx

    def load(self, v):
        return -LAPLACIAN_OF_EXACT * v * ngs.dx(bonus_intorder=4)

    def exact_solution(self):
        return EXACT

    def is_linear(self, parameters):
        return True


def check_convergence(results):
    assert all(results.converged)
    assert all(e1 < e0 for e0, e1 in zip(results.error, results.error[1:]))


def test_semilinear_problem_with_hilbert_test_space():
    results = solve(Semilinear(), max_meshes=4)
    check_convergence(results)
    assert results.method[0] == "direct"


def test_linear_problem_with_banach_test_space():
    results = solve(PoissonWithBanachTestNorm(), max_meshes=4)
    check_convergence(results)
    assert all(iterations > 1 for iterations in results.newton_iterations)
