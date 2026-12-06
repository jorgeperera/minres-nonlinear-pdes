"""Checks that FEniCSx is installed and gives the expected results.

The test solves the Poisson problem -Δu = f in the unit square, with homogeneous
Dirichlet conditions and exact solution u = sin(πx) sin(πy), using continuous
piecewise linear elements on structured triangular meshes with n = 8, 16, 32, 64
cells per side. The error in the H1 seminorm must decrease like h, that is, by a
factor close to 2 each time n is doubled.
"""

import math

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI

import minres_fenicsx


def h1_seminorm_errors(sizes=(8, 16, 32, 64)):
    errors = []
    for n in sizes:
        domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
        space = fem.functionspace(domain, ("Lagrange", 1))
        x = ufl.SpatialCoordinate(domain)
        u_exact = ufl.sin(math.pi * x[0]) * ufl.sin(math.pi * x[1])
        f = 2 * math.pi**2 * u_exact
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        domain.topology.create_connectivity(1, 2)
        facets = mesh.exterior_facet_indices(domain.topology)
        bc = fem.dirichletbc(0.0, fem.locate_dofs_topological(space, 1, facets), space)
        problem = LinearProblem(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx, f * v * ufl.dx, bcs=[bc],
                                petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                                petsc_options_prefix="poisson_")
        uh = problem.solve()
        difference = ufl.grad(uh) - ufl.grad(u_exact)
        integral = fem.assemble_scalar(fem.form(ufl.inner(difference, difference) * ufl.dx(degree=4)))
        errors.append(math.sqrt(integral))
    return errors


def test_package_version():
    assert minres_fenicsx.__version__


def test_poisson_convergence_rate():
    errors = h1_seminorm_errors()
    rates = [math.log2(e_coarse / e_fine) for e_coarse, e_fine in zip(errors, errors[1:])]
    assert all(0.9 < rate < 1.1 for rate in rates), rates
    assert np.all(np.isfinite(errors))
