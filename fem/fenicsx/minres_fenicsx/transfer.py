r"""Carrying a solution from one mesh to the refined mesh.

Nested iteration starts Newton on a refined mesh from the solution on the previous mesh.
The trial component :math:`u_h` is continuous and piecewise linear, and these spaces are
nested, so it can be represented exactly on the refined mesh. The Crouzeix–Raviart space of
:math:`r_h` is not nested. Both components are therefore copied, before the refinement,
into continuous piecewise linear functions whose value at each vertex is the average of the
values of the component on the adjacent elements. On the refined mesh the copies are
interpolated into the spaces of the mixed system (``interpolate_nonmatching``, which
evaluates a function of another mesh at the interpolation points). The copy of :math:`u_h`
is exact; the copy of :math:`r_h` is an approximation, which is enough for an initial guess.

The average is computed here because ``interpolate`` of DOLFINx, applied to a Crouzeix–Raviart
function, keeps at each vertex the value of :math:`r_h` on one of the adjacent elements. The
restrictions of :math:`r_h` to these elements differ at the vertex, and for :math:`p = 10` in
Problem 2 the initial guess built from such a copy has a residual ten times larger, and the
direct attempt of nested iteration fails where the average lets it converge (Section 5 of the
appendix notebook ``A_library_comparison``).
"""

import numpy as np
from dolfinx import fem


class SolutionTransfer:
    """Keeps continuous piecewise linear copies of the components of the solution."""

    def __init__(self, components=2):
        self.components = components
        self.copies = None

    def save(self, state):
        """Store the components of ``state``. Call it just before refining the mesh."""
        mesh = state.function_space.mesh
        linear_space = fem.functionspace(mesh, ("Lagrange", 1))
        n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
        n_vertices = linear_space.dofmap.index_map.size_local
        dofs = np.array([linear_space.dofmap.cell_dofs(cell) for cell in range(n_cells)])
        points = linear_space.tabulate_dof_coordinates()[dofs.reshape(-1)]
        cells = np.repeat(np.arange(n_cells, dtype=np.int32), dofs.shape[1])
        count = np.bincount(dofs.reshape(-1), minlength=n_vertices)
        self.copies = []
        for i in range(self.components):
            # the value of the component at each vertex of each element, averaged over the elements
            values = state.sub(i).eval(points, cells).reshape(-1)
            copy = fem.Function(linear_space)
            copy.x.array[:] = np.bincount(dofs.reshape(-1), weights=values, minlength=n_vertices) / count
            self.copies.append(copy)

    def initial_guess(self, system):
        """A function that writes the stored solution into a state on the refined mesh.

        The function returns ``False`` if the result contains values that are not finite.
        The boundary values are those of the problem.
        """

        def write(state):
            state.x.array[:] = 0.0
            mesh = system.mesh
            cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int32)
            for i, copy in enumerate(self.copies):
                space, dofs = system.space.sub(i).collapse()
                component = fem.Function(space)
                data = fem.create_interpolation_data(space, copy.function_space, cells)
                component.interpolate_nonmatching(copy, cells, data)
                state.x.array[dofs] = component.x.array
            return system.impose_boundary_values(state)

        return write
