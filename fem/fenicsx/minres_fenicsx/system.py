r"""The mixed system of MinRes on one mesh.

Let :math:`A_h` be the operator of the problem, :math:`F_h` its data and
:math:`J_{q,\mathbb{V}_h}` the duality map of the discrete test space :math:`\mathbb{V}_h`
(see :mod:`minres_fenicsx.norms`). The discrete MinRes solution :math:`u_h \in \mathbb{U}_h`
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
* ``"exact"``: the full derivative of :math:`\Phi`, computed by UFL from the symbolic
  expression (``ufl.derivative``).

FEniCSx compiles every form. The forms are compiled once per mesh, and the parameters enter
them as constants (:class:`~minres_fenicsx.problem.ParameterConstants`), so changing their
values does not require a new compilation. Vectors are NumPy arrays indexed by the degrees of
freedom of the mixed space. The implementation runs on one process.
"""

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc
from petsc4py import PETSc

from dolfinx import mesh as dmesh

from .problem import ParameterConstants


def lu_solver(comm, factorization="umfpack"):
    r"""A direct solver: a PETSc linear solver with an LU factorization and no iterations.

    ``factorization`` is the package that computes the factorization: ``"umfpack"`` (the
    default here, as in NGSolve), ``"petsc"`` (the default of PETSc), ``"mumps"``, ... The LU
    factorization of PETSc fixes the order of the pivots from the sparsity pattern and stops
    when a pivot is smaller than :math:`2.2 \cdot 10^{-14}` in absolute value, a test that does
    not depend on the scale of the matrix. For exponents far from 2 it stops on Jacobians that
    UMFPACK factorizes, and on Jacobians that are singular in floating-point arithmetic, from
    which UMFPACK returns a finite correction and Newton's method goes on (see Section 3 of
    the appendix notebook ``A_library_comparison``).
    """
    solver = PETSc.KSP().create(comm)
    solver.setType("preonly")
    solver.getPC().setType("lu")
    solver.getPC().setFactorSolverType(factorization)
    return solver


def dirichlet_facets(mesh, marker):
    """The boundary facets whose vertices all satisfy ``marker`` (see
    :meth:`~minres_fenicsx.problem.Problem.dirichlet_boundary`)."""
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary = dmesh.exterior_facet_indices(mesh.topology)
    marked = dmesh.locate_entities_boundary(mesh, tdim - 1, marker)
    return np.intersect1d(boundary, marked)


class MinResSystem:
    """Assembles and solves the MinRes mixed system of a problem on a mesh."""

    def __init__(self, problem, formulation, mesh):
        if mesh.comm.size > 1:
            raise NotImplementedError("minres_fenicsx runs on a single process.")
        self.problem = problem
        self.formulation = formulation
        self.mesh = mesh
        self.space = formulation.space(mesh)
        self.constants = ParameterConstants(mesh, problem)

        # Dirichlet degrees of freedom of both components.
        tdim = mesh.topology.dim
        self.facets = dirichlet_facets(mesh, problem.dirichlet_boundary)
        self.trial_space, self._trial_dofs = self.space.sub(1).collapse()
        fixed = [fem.locate_dofs_topological(self.space.sub(i), tdim - 1, self.facets) for i in (0, 1)]
        self._bcs = [fem.dirichletbc(PETSc.ScalarType(0), dofs, self.space.sub(i)) for i, dofs in enumerate(fixed)]
        size = self.space.dofmap.index_map.size_local * self.space.dofmap.index_map_bs
        self._free = np.full(size, True)
        self._free[np.concatenate(fixed)] = False

        # The forms are written once on a work function and assembled again for every state.
        self._work = fem.Function(self.space)
        self._forms = {}
        #: The PETSc linear solver of :meth:`solve`, an LU factorization with UMFPACK.
        self.linear_solver = lu_solver(mesh.comm)
        self._matrix = None

    # ------------------------------------------------------------------ sizes
    @property
    def ndofs(self):
        """Number of degrees of freedom of the mixed system."""
        return int(self._free.size)

    @property
    def free(self):
        """Boolean mask of the degrees of freedom that are not fixed by boundary conditions."""
        return self._free

    # -------------------------------------------------------------- functions
    def new_state(self):
        """A zero function for :math:`x = (r_h, u_h)`."""
        return fem.Function(self.space)

    def lifting(self):
        """The function that is zero except on the Dirichlet boundary, where :math:`u_h`
        takes the values of the interpolant of the boundary data."""
        lift = self.new_state()
        data = self.problem.dirichlet_data()
        if data is not None:
            interpolant = fem.Function(self.trial_space)
            interpolant.interpolate(data)
            fixed = ~self._free
            values = np.zeros_like(lift.x.array)
            values[self._trial_dofs] = interpolant.x.array
            lift.x.array[fixed] = values[fixed]
        return lift

    def impose_boundary_values(self, state):
        """Copy the boundary values of :meth:`lifting` into ``state``.

        Returns ``False`` if ``state`` contains values that are not finite.
        """
        values = state.x.array
        fixed = ~self._free
        values[fixed] = self.lifting().x.array[fixed]
        return bool(np.isfinite(values).all())

    # ---------------------------------------------------------------- forms
    def _residual_form(self, x):
        problem, parameters = self.problem, self.constants
        r, u = ufl.split(x)
        v, w = ufl.TestFunctions(self.space)
        return (
            -problem.load(v)
            + problem.test_norm.duality_map(r, v, parameters)
            + problem.operator(u, v, parameters)
            + problem.operator_derivative(u, w, r, parameters)
        )

    def _form(self, name):
        """The compiled form ``name`` ("residual", "symmetric" or "exact")."""
        if name not in self._forms:
            self._forms[name] = fem.form(self._build_form(name))
        return self._forms[name]

    def _build_form(self, name):
        problem, parameters = self.problem, self.constants
        if name == "residual":
            return self._residual_form(self._work)
        if name == "symmetric":
            r_h, u_h = ufl.split(self._work)
            dr, du = ufl.TrialFunctions(self.space)
            v, w = ufl.TestFunctions(self.space)
            return (
                problem.test_norm.duality_map_derivative(r_h, dr, v, parameters)
                + problem.operator_derivative(u_h, du, v, parameters)
                + problem.operator_derivative(u_h, w, dr, parameters)
            )
        if name == "exact":
            return ufl.derivative(self._residual_form(self._work), self._work, ufl.TrialFunction(self.space))
        raise ValueError(f"Unknown kind of Jacobian: {name!r}")

    def _load_state(self, state, parameters):
        self.constants.update(parameters)
        self._work.x.array[:] = state.x.array

    def residual(self, state, parameters):
        """The vector of :math:`\\langle \\Phi(x), y\\rangle` for all basis functions :math:`y`."""
        form = self._form("residual")
        self._load_state(state, parameters)
        vector = fem.assemble_vector(form)
        return vector.array.copy()

    def jacobian(self, state, parameters, kind="symmetric"):
        """The Jacobian of :math:`\\Phi` at ``state``, as a PETSc matrix in which the rows and
        columns of the fixed degrees of freedom are replaced by those of the identity.

        The matrix is reused by the next call, so it should be used before :meth:`jacobian`
        is called again.
        """
        form = self._form(kind)
        self._load_state(state, parameters)
        if self._matrix is None or self._matrix_kind != kind:
            self._matrix = petsc.create_matrix(form)
            self._matrix_kind = kind
        self._matrix.zeroEntries()
        petsc.assemble_matrix(self._matrix, form, bcs=self._bcs)
        self._matrix.assemble()
        return self._matrix

    # -------------------------------------------------------------- algebra
    def solve(self, jacobian, rhs):
        """Solve ``jacobian * x = rhs`` for the free dofs (zero on the others)."""
        right = jacobian.createVecRight()
        right.array[:] = np.where(self._free, rhs, 0.0)
        solution = jacobian.createVecLeft()
        self.linear_solver.setOperators(jacobian)
        self.linear_solver.solve(right, solution)
        values = solution.array.copy()
        if not np.isfinite(values).all():
            raise ArithmeticError("The linear solve produced values that are not finite.")
        return values

    def free_norm(self, vector):
        """Euclidean norm of the entries of ``vector`` that belong to free dofs."""
        return float(np.linalg.norm(vector[self._free]))
