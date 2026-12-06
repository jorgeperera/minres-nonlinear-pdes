r"""Carrying a solution from one mesh to the refined mesh.

Nested iteration starts Newton on a refined mesh from the solution on the previous mesh.
The trial component :math:`u_h` is continuous and piecewise linear, and these spaces are
nested, so it can be represented exactly on the refined mesh. The Crouzeix–Raviart space of
:math:`r_h` is not nested. Both components are therefore copied, before the refinement,
into continuous piecewise linear grid functions that NGSolve updates automatically when the
mesh is refined (``autoupdate=True``). On the refined mesh the copies are interpolated back
into the spaces of the mixed system. The copy of :math:`u_h` is exact; the copy of
:math:`r_h` is an approximation, which is enough for an initial guess.
"""

import ngsolve as ngs


class SolutionTransfer:
    """Keeps continuous piecewise linear copies of the components of the solution."""

    def __init__(self, mesh, components=2):
        self.copies = [
            ngs.GridFunction(ngs.H1(mesh, order=1, autoupdate=True), autoupdate=True)
            for _ in range(components)
        ]

    def save(self, state):
        """Store the components of ``state``. Call it just before refining the mesh."""
        for copy, component in zip(self.copies, state.components):
            copy.Set(component)

    def initial_guess(self, system):
        """A function that writes the stored solution into a state on the refined mesh.

        The function returns ``False`` if the result contains values that are not finite.
        The boundary values are those of the problem.
        """

        def write(state):
            state.vec[:] = 0.0
            for component, copy in zip(state.components, self.copies):
                component.Set(copy)
            return system.impose_boundary_values(state)

        return write
