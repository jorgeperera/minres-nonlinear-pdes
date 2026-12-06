"""Checks that NGSolve is installed and gives the expected results.

The test solves the Poisson problem -Δu = f in the unit square, with homogeneous
Dirichlet conditions and exact solution u = sin(πx) sin(πy), using continuous
piecewise linear elements on structured triangular meshes with n = 8, 16, 32, 64
cells per side. The error in the H1 seminorm must decrease like h, that is, by a
factor close to 2 each time n is doubled.
"""

import math

import ngsolve as ngs
from ngsolve.meshes import MakeStructured2DMesh

import minres_ngsolve


def h1_seminorm_errors(sizes=(8, 16, 32, 64)):
    x, y = ngs.x, ngs.y
    u_exact = ngs.sin(math.pi * x) * ngs.sin(math.pi * y)
    grad_exact = ngs.CoefficientFunction(
        (
            math.pi * ngs.cos(math.pi * x) * ngs.sin(math.pi * y),
            math.pi * ngs.sin(math.pi * x) * ngs.cos(math.pi * y),
        )
    )
    f = 2 * math.pi**2 * u_exact

    errors = []
    for n in sizes:
        mesh = MakeStructured2DMesh(quads=False, nx=n, ny=n)
        fes = ngs.H1(mesh, order=1, dirichlet=".*")
        u, v = fes.TnT()
        a = ngs.BilinearForm(ngs.grad(u) * ngs.grad(v) * ngs.dx).Assemble()
        rhs = ngs.LinearForm(f * v * ngs.dx(bonus_intorder=3)).Assemble()
        uh = ngs.GridFunction(fes)
        uh.vec.data = a.mat.Inverse(fes.FreeDofs()) * rhs.vec
        diff = ngs.grad(uh) - grad_exact
        errors.append(math.sqrt(ngs.Integrate(diff * diff, mesh, order=4)))
    return errors


def test_package_version():
    assert minres_ngsolve.__version__


def test_poisson_convergence_rate():
    errors = h1_seminorm_errors()
    rates = [math.log2(e_coarse / e_fine) for e_coarse, e_fine in zip(errors, errors[1:])]
    assert all(0.9 < rate < 1.1 for rate in rates), rates
