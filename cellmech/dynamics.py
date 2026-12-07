"""Mechanism evolution with RK45 and Guest–Hutchinson/PSD stopping events."""

from dataclasses import dataclass, field
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from .geometry import coordinates, construct_x, indices, periodicity_matrix
from .stiffness import (bar_stiffness, panel_stiffness, panel_maps,
                        condensed_stiffness, symmetric)


@dataclass
class Mechanism:
    """Reference cell and fixed maps for the evolution equations.

    Supply panels for a 3D rigid-panel cell; omit them for a planar bar cell.
    boundary_pairs, when supplied, identifies the two lattice translations.
    constraints may override the matrix built from periodic_pairs.
    """

    x: np.ndarray
    bars: np.ndarray
    periodic_pairs: np.ndarray
    panels: tuple | None = None
    boundary_pairs: np.ndarray | None = None
    constraints: np.ndarray | None = None
    dim: int = field(init=False)
    x_map: np.ndarray = field(init=False, repr=False)
    null_basis: np.ndarray = field(init=False, repr=False)
    lattice_0: np.ndarray | None = field(init=False, repr=False)
    _maps: tuple | None = field(init=False, repr=False)

    def __post_init__(self):
        self.dim = 2 if self.panels is None else 3
        points = coordinates(self.x, self.dim)
        self.x = points.ravel().copy()
        self.bars = indices(self.bars, len(points), 2).copy()
        self.periodic_pairs = indices(self.periodic_pairs, len(points), 2).copy()
        if self.constraints is None:
            self.constraints = periodicity_matrix(self.periodic_pairs, len(points), self.dim)
        else:
            self.constraints = np.asarray(self.constraints, dtype=float).copy()
            if (self.constraints.ndim != 2 or self.constraints.shape[1] != self.x.size
                    or not np.all(np.isfinite(self.constraints))):
                raise ValueError("constraints must be a finite matrix with one column per coordinate")
        self.null_basis = null_space(self.constraints)
        self.x_map = construct_x(self.x, self.dim)[:, :3]
        self._maps = None if self.panels is None else panel_maps(self.panels, len(points))
        self.lattice_0 = None
        if self.boundary_pairs is not None:
            self.boundary_pairs = indices(self.boundary_pairs, len(points), 2).copy()
            if self.boundary_pairs.shape != (2, 2):
                raise ValueError("boundary_pairs must have shape (2, 2)")
            self.lattice_0 = self.lattice(self.x)
            if self.dim == 2 and abs(np.linalg.det(self.lattice_0)) < 1e-14:
                raise ValueError("Reference lattice vectors must be independent")

    def lattice(self, y):
        if self.boundary_pairs is None:
            raise ValueError("Two boundary_pairs are required to identify the lattice")
        points = np.asarray(y).reshape(-1, self.dim)
        return (points[self.boundary_pairs[:, 1]] - points[self.boundary_pairs[:, 0]]).T

    def stiffness(self, y, velocity=None):
        if self.panels is None:
            return bar_stiffness(y, self.bars, velocity)
        return panel_stiffness(y, velocity=velocity, maps=self._maps)

    def effective(self, y):
        """Return (C, P, GH) at the current nodal positions."""
        return condensed_stiffness(self.stiffness(y), self.x_map, self.null_basis)

    def gh_eigenvalues(self, y):
        k = self.stiffness(y)
        return np.linalg.eigvalsh(symmetric(self.null_basis.T @ k @ self.null_basis))

    def initial_state(self, *, reverse=False, e0=None, gh_tol=1e-12, mode_tol=1e-8,
                      require_zero_mode=False):
        gh_eigs = self.gh_eigenvalues(self.x)
        if gh_eigs.size and gh_eigs[0] <= gh_tol:
            raise ValueError("Initial cell has Guest–Hutchinson modes; perturb the reference geometry")
        c, _, _ = self.effective(self.x)
        eigs, vectors = np.linalg.eigh(c)
        scale = max(1., np.linalg.norm(c, 2))
        if eigs[1] - eigs[0] <= mode_tol * scale:
            raise ValueError("The smallest stiffness eigenvalue must be simple for the tangent solve")
        if abs(eigs[0]) > mode_tol * scale:
            message = (f"Initial minimum stiffness is {eigs[0]:.6g}, not zero; "
                       "smallest-eigenmode evolution can change bar lengths and panel shapes")
            if require_zero_mode:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        if e0 is None:
            e = vectors[:, 0]
            # eig/eigh signs differ between libraries. Make Python's choice explicit.
            if e[np.argmax(np.abs(e))] < 0:
                e = -e
        else:
            e = np.asarray(e0, dtype=float)
            if e.shape != (3,) or not np.all(np.isfinite(e)) or np.linalg.norm(e) == 0:
                raise ValueError("e0 must be a finite nonzero strain vector of length three")
            e = e / np.linalg.norm(e)
            if np.linalg.norm(c @ e - eigs[0]*e) > mode_tol * scale:
                raise ValueError("e0 must be an eigenvector for the initial minimum stiffness")
        if reverse:
            e = -e
        return np.concatenate((e, [1., 1., 0.], self.x))


def mechanism_ode(t, state, model):
    """Return [edot, sdot, ydot], preserving the MATLAB state layout."""
    e, y = state[:3], state[6:]
    c, p, _ = model.effective(y)
    lambda_min = np.linalg.eigvalsh(c)[0]
    u = p @ model.x_map @ e
    axis = np.eye(3)[np.argmin(np.abs(e))]
    v1 = np.cross(e, axis)
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(e, v1)
    v2 /= np.linalg.norm(v2)
    tangent = np.column_stack((v1, v2))
    operator = symmetric(tangent.T @ (c - lambda_min*np.eye(3)) @ tangent)
    if np.linalg.cond(operator) > 1e12:
        warnings.warn(f"Ill-conditioned tangent operator at t={t:.6g}", RuntimeWarning, stacklevel=2)
    _, kdot = model.stiffness(y, u)
    du_c = model.x_map.T @ p.T @ kdot @ p @ model.x_map
    f = -tangent @ np.linalg.solve(operator, tangent.T @ du_c @ e)
    return np.concatenate((f, e, u))


def gh_event_value(state, model, tol=1e-12):
    eigs = model.gh_eigenvalues(state[6:])
    # A fully constrained correction space (the four-bar example) has no GH modes.
    return float(eigs[0] - tol) if eigs.size else 1.


def psd_event_value(state, model, tol=1e-12):
    if model.dim == 2:
        if model.lattice_0 is None:
            raise ValueError("Planar PSD checks require boundary_pairs")
        # MATLAB's right division: lattice / lattice_0.
        stretch = np.linalg.solve(model.lattice_0.T, model.lattice(state[6:]).T).T
        return float(np.linalg.det(stretch) - tol)
    s1, s2, s3 = state[3:6]
    stretch = np.array([[s1, s3/2, 0.], [s3/2, s2, 0.], [0., 0., 1.]])
    return float(np.linalg.eigvalsh(stretch)[0] - tol)


def integrate(model, duration=1., *, reverse=False, e0=None, rtol=1e-7,
              atol=1e-9, events="gh", gh_tol=1e-12, psd_tol=1e-12,
              max_step=np.inf, t_eval=None, require_zero_mode=False):
    """Integrate using solve_ivp(RK45), the counterpart to ode45.

    events='gh' matches the active MATLAB script; 'combined' also enables PSD.
    'none' disables terminal events. Event values never solve a singular GH system.
    Returns SciPy's OdeResult, including t, y, t_events, y_events and status.
    """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")
    if events not in ("gh", "combined", "none"):
        raise ValueError("events must be 'gh', 'combined', or 'none'")
    if gh_tol <= 0 or psd_tol <= 0:
        raise ValueError("Event tolerances must be positive")
    initial = model.initial_state(reverse=reverse, e0=e0, gh_tol=gh_tol,
                                   require_zero_mode=require_zero_mode)

    def gh(t, state):
        return gh_event_value(state, model, gh_tol)

    def psd(t, state):
        return psd_event_value(state, model, psd_tol)

    gh.terminal = psd.terminal = True
    gh.direction = psd.direction = -1
    if events == "combined":
        psd(0., initial)  # Validate required lattice data before starting.
    active = None if events == "none" else [gh] if events == "gh" else [gh, psd]
    result = solve_ivp(lambda t, q: mechanism_ode(t, q, model), (0., duration), initial,
                       method="RK45", rtol=rtol, atol=atol, events=active,
                       max_step=max_step, t_eval=t_eval, dense_output=True)
    if not result.success:
        raise RuntimeError(f"Mechanism integration failed: {result.message}")
    return result
