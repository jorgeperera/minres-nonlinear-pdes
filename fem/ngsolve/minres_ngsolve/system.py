r"""The mixed system of MinRes on one mesh.

Let :math:`A_h` be the operator of the problem, :math:`F_h` its data and
:math:`J_{q,\mathbb{V}_h}` the duality map of the discrete test space :math:`\mathbb{V}_h`
(see :mod:`minres_ngsolve.norms`). The discrete MinRes solution :math:`u_h \in \mathbb{U}_h`
and its residual representative :math:`r_h \in \mathbb{V}_h` satisfy

.. math::

    \langle J_{q,\mathbb{V}_h}(r_h), v_h\rangle + \langle A_h(u_h), v_h\rangle
        &= \langle F_h, v_h\rangle && \forall\, v_h \in \mathbb{V}_h, \\
    \langle \nabla A_h(u_h)\, w_h, r_h\rangle &= 0 && \forall\, w_h \in \mathbb{U}_h,

where all pairings are between :math:`(\mathbb{V}_h)^*` and :math:`\mathbb{V}_h`, and
:math:`\nabla A_h(u_h)\, w_h` is the derivative of :math:`A_h` at :math:`u_h` in the direction
:math:`w_h`. The first equation says that :math:`J_{q,\mathbb{V}_h}(r_h)` coincides with the
residual :math:`F_h - A_h(u_h)` on :math:`\mathbb{V}_h`; the second one is the first-order
optimality condition of the minimization. We write the system as :math:`\Phi(x) = 0` with
:math:`x = (r_h, u_h)`, test functions :math:`y = (v_h, w_h)` and

.. math::

    \langle \Phi(x), y \rangle = -\langle F_h, v_h\rangle + \langle J_{q,\mathbb{V}_h}(r_h), v_h\rangle
        + \langle A_h(u_h), v_h\rangle + \langle \nabla A_h(u_h)\, w_h, r_h\rangle.

Two Jacobians are available for Newton's method:

* ``"symmetric"``: the derivative of :math:`\Phi` without the second derivative of :math:`A_h`,

  .. math::

      \langle \nabla J_{q,\mathbb{V}_h}(r_h)\,\delta r, v_h\rangle
      + \langle \nabla A_h(u_h)\,\delta u, v_h\rangle + \langle \nabla A_h(u_h)\, w_h, \delta r\rangle,

  a symmetric saddle-point matrix, because the derivative of the duality map is symmetric.
  The term that is left out, :math:`\langle \nabla^2 A_h(u_h)[\delta u, w_h], r_h\rangle`, is
  linear in the residual representative :math:`r_h`.
* ``"exact"``: the full derivative of :math:`\Phi`, computed by NGSolve from the symbolic
  expression (``AssembleLinearization``).
"""

import ngsolve as ngs
import numpy as np


class MinResSystem:
    """Assembles and solves the MinRes mixed system of a problem on a mesh."""

    def __init__(self, problem, formulation, mesh):
        self.problem = problem
        self.formulation = formulation
        self.mesh = mesh
        self.space = formulation.space(mesh, problem.dirichlet)
        self.free_dofs = self.space.FreeDofs()
        self._free = np.array(self.free_dofs, dtype=bool)
        # After a refinement NGSolve keeps the edges of the coarser meshes in its tables;
        # the Crouzeix-Raviart dofs on them are marked as unused and take no part.
        self._unused = np.array(
            [self.space.CouplingType(i) == ngs.COUPLING_TYPE.UNUSED_DOF for i in range(self.space.ndof)],
            dtype=bool,
        )
        # The forms are written once on a work grid function and assembled again for every
        # state, as long as the parameter values do not change.
        self._work = ngs.GridFunction(self.space)
        self._parameters_key = None
        self._forms = {}

    # ------------------------------------------------------------------ sizes
    @property
    def ndofs(self):
        """Number of degrees of freedom actually used on this mesh."""
        return int(np.count_nonzero(~self._unused))

    # --------------------------------------------------------- grid functions
    def new_state(self):
        """A zero grid function for :math:`x = (r_h, u_h)`."""
        return ngs.GridFunction(self.space)

    def lifting(self):
        """The grid function that is zero except on the Dirichlet boundary, where
        :math:`u_h` takes (an interpolant of) the boundary data."""
        lift = ngs.GridFunction(self.space)
        lift.vec[:] = 0.0
        data = self.problem.dirichlet_data()
        if data is not None:
            lift.components[1].Set(data, definedon=self.mesh.Boundaries(self.problem.dirichlet))
        return lift

    def impose_boundary_values(self, state):
        """Copy the boundary values of :meth:`lifting` into ``state`` and zero the unused dofs.

        Returns ``False`` if ``state`` contains values that are not finite.
        """
        lift = self.lifting()
        values = state.vec.FV().NumPy()
        fixed = ~self._free
        values[fixed] = lift.vec.FV().NumPy()[fixed]
        values[self._unused] = 0.0
        return bool(np.isfinite(values).all())

    # ---------------------------------------------------------------- forms
    def _residual_terms(self, r, u, v, w, parameters):
        problem = self.problem
        return (
            (-1) * problem.load(v)
            + problem.test_norm.duality_map(r, v, parameters)
            + problem.operator(u, v, parameters)
            + problem.operator_derivative(u, w, r, parameters)
        )

    def _form(self, name, parameters):
        """The form ``name`` ("residual", "symmetric" or "exact") for these parameter values,
        built on the work grid function the first time it is needed."""
        key = tuple(sorted(parameters.items()))
        if key != self._parameters_key:
            self._parameters_key = key
            self._forms = {}
        if name not in self._forms:
            self._forms[name] = self._build_form(name, parameters)
        return self._forms[name]

    def _build_form(self, name, parameters):
        problem = self.problem
        r_h, u_h = self._work.components
        dr, du = self.space.TrialFunction()
        v, w = self.space.TestFunction()
        if name == "residual":
            form = ngs.LinearForm(self.space)
            form += self._residual_terms(r_h, u_h, v, w, parameters)
        elif name == "symmetric":
            form = ngs.BilinearForm(self.space)
            form += (
                problem.test_norm.duality_map_derivative(r_h, dr, v, parameters)
                + problem.operator_derivative(u_h, du, v, parameters)
                + problem.operator_derivative(u_h, w, dr, parameters)
            )
        elif name == "exact":
            form = ngs.BilinearForm(self.space)
            form += self._residual_terms(dr, du, v, w, parameters)
        else:
            raise ValueError(f"Unknown kind of Jacobian: {name!r}")
        return form

    def residual(self, state, parameters):
        """The vector of :math:`\\langle \\Phi(x), y\\rangle` for all basis functions :math:`y`."""
        form = self._form("residual", parameters)
        self._work.vec.data = state.vec
        form.Assemble()
        vector = form.vec.CreateVector()
        vector.data = form.vec
        return vector

    def jacobian(self, state, parameters, kind="symmetric"):
        """The Jacobian of :math:`\\Phi` at ``state`` (an assembled bilinear form).

        The form is reused by the next call with the same parameter values, so it should be
        used before :meth:`jacobian` is called again.
        """
        form = self._form(kind, parameters)
        self._work.vec.data = state.vec
        if kind == "exact":
            form.AssembleLinearization(self._work.vec)
        else:
            form.Assemble()
        return form

    # -------------------------------------------------------------- algebra
    def solve(self, jacobian, rhs):
        """Solve ``jacobian * x = rhs`` for the free dofs (zero on the others)."""
        solution = rhs.CreateVector()
        solution.data = jacobian.mat.Inverse(self.free_dofs) * rhs
        return solution

    def free_norm(self, vector):
        """Euclidean norm of the entries of ``vector`` that belong to free dofs."""
        return float(np.linalg.norm(vector.FV().NumPy()[self._free]))
