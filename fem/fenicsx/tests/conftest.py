r"""The default choices of NGSolve that change the results, written with FEniCSx.

The tutorial uses the default settings of each library, except where a default makes the
FEniCSx version fail (the direct solver and the copy of :math:`r_h` before a refinement, see
notebooks 02 and 05), and the notebooks explain where the results of the two versions differ.
The remaining differences come from the following choices.

* **Quadrature.** NGSolve integrates the forms of elements of degree 1 with a rule of
  degree 2, the midpoints of the edges with equal weights on triangles. FEniCSx estimates
  the degree from the integrand, which only matters for the load
  :math:`\int_\Omega f\, v_h \,dx`.
* **Boundary values.** NGSolve's ``Set(g, definedon=mesh.Boundaries(".*"))`` gives at each
  boundary vertex the average of the local :math:`L^2`-projections of :math:`g` on the
  adjacent boundary edges, computed with the two-point Gauss rule. FEniCSx interpolates.

The fixture :func:`ngsolve_choices` replaces these choices of the module by those of
NGSolve. The tests use it to check that the remaining part of the implementation, which
follows the same theory and the same algorithms, gives the results of NGSolve.
"""

import basix
import numpy as np
import pytest
import ufl
from dolfinx import mesh as dmesh

import minres_fenicsx.problems.p_laplacian as p_laplacian
import minres_fenicsx.system as system

#: The quadrature rule of degree 2 of NGSolve on the reference triangle.
NGSOLVE_POINTS = np.array([[0.0, 0.5], [0.5, 0.0], [0.5, 0.5]])
NGSOLVE_WEIGHTS = np.full(3, 1.0 / 6.0)


def ngsolve_load(self, v):
    domain = ufl.domain.extract_unique_domain(v)
    metadata = {"quadrature_rule": "custom", "quadrature_points": NGSOLVE_POINTS,
                "quadrature_weights": NGSOLVE_WEIGHTS}
    return self.source(ufl.SpatialCoordinate(domain)) * v * ufl.Measure("dx", domain=domain, metadata=metadata)


def ngsolve_boundary_values(mesh, trial_space, data, facets):
    """Coefficients of the function computed by NGSolve's ``Set`` on the boundary (2D)."""
    mesh.topology.create_connectivity(1, 0)
    mesh.topology.create_connectivity(2, 0)
    facet_vertices = mesh.topology.connectivity(1, 0)
    cell_vertices = mesh.topology.connectivity(2, 0)
    n_vertices = mesh.topology.index_map(0).size_local
    vertex_dof = np.full(n_vertices, -1, dtype=np.int64)
    for cell in range(mesh.topology.index_map(2).size_local):
        vertex_dof[cell_vertices.links(cell)] = trial_space.dofmap.cell_dofs(cell)
    nodes = dmesh.entities_to_geometry(mesh, 0, np.arange(n_vertices, dtype=np.int32)).reshape(-1)
    coordinates = mesh.geometry.x[nodes]
    points, weights = basix.make_quadrature(basix.CellType.interval, 3)
    shape = np.column_stack([1.0 - points.sum(axis=1), points])
    mass = shape.T @ (weights[:, None] * shape)
    total = np.zeros(trial_space.dofmap.index_map.size_local)
    count = np.zeros_like(total)
    for facet in facets:
        vertices = facet_vertices.links(facet)
        physical = shape @ coordinates[vertices]
        values = np.asarray(data(physical.T), dtype=float) * np.ones(len(weights))
        dofs = vertex_dof[vertices]
        total[dofs] += np.linalg.solve(mass, shape.T @ (weights * values))
        count[dofs] += 1
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def ngsolve_lifting(self):
    lift = self.new_state()
    data = self.problem.dirichlet_data()
    if data is not None:
        facets = system.dirichlet_facets(self.mesh, self.problem.dirichlet_boundary)
        lift.x.array[self._trial_dofs] = ngsolve_boundary_values(self.mesh, self.trial_space, data, facets)
    return lift


@pytest.fixture
def ngsolve_choices(monkeypatch):
    """Replace the quadrature of the load and the boundary values by those of NGSolve."""
    monkeypatch.setattr(p_laplacian.PLaplacian, "load", ngsolve_load)
    monkeypatch.setattr(system.MinResSystem, "lifting", ngsolve_lifting)
