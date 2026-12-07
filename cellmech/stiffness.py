"""Bar and rigid-panel energies and their analytic directional derivatives."""

import numpy as np
from scipy.linalg import null_space

from .geometry import coordinates, indices


def symmetric(a):
    return (a + a.T) / 2


def cross_matrix(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def bar_stiffness(y, bars, velocity=None):
    """Return K, or (K, D_velocity K) when velocity is supplied.

    This is the unit-direction bar energy used by barStiffness in MATLAB.
    Collapsed bars have undefined directions and are rejected explicitly.
    """
    points = coordinates(y, 2)
    bars = indices(bars, len(points), 2)
    speed = None if velocity is None else np.asarray(velocity, dtype=float).reshape(points.shape)
    k = np.zeros((points.size, points.size))
    kdot = np.zeros_like(k) if speed is not None else None
    for i, j in bars:
        delta = points[i] - points[j]
        length = np.linalg.norm(delta)
        if length <= np.finfo(float).eps * max(1., np.max(np.abs(points[[i, j]]))):
            raise ValueError(f"Collapsed bar ({i}, {j}); its direction is undefined")
        normal = delta / length
        block = np.outer(normal, normal)
        if speed is not None:
            ndot = (np.eye(2) - block) @ (speed[i] - speed[j]) / length
            blockdot = np.outer(ndot, normal) + np.outer(normal, ndot)
        for a, b, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
            k[2*a:2*a+2, 2*b:2*b+2] += sign * block
            if speed is not None:
                kdot[2*a:2*a+2, 2*b:2*b+2] += sign * blockdot
    return symmetric(k) if speed is None else (symmetric(k), symmetric(kdot))


def panel_maps(panels, num_nodes):
    """Cache centered coordinate selectors, restricted to each panel's DOFs."""
    result = []
    for panel in panels:
        panel = indices(panel, num_nodes)
        if panel.ndim != 1 or len(panel) < 3 or len(np.unique(panel)) != len(panel):
            raise ValueError("Each panel must contain at least three distinct nodes")
        dofs = (3*panel[:, None] + np.arange(3)).ravel()
        centered = np.kron(np.eye(len(panel)) - np.ones((len(panel), len(panel)))/len(panel), np.eye(3))
        result.append((dofs, centered.reshape(len(panel), 3, len(dofs))))
    if not result:
        raise ValueError("At least one rigid panel is required")
    return tuple(result)


def panel_stiffness(y, panels=None, velocity=None, *, maps=None):
    """Return the rigid-panel Hessian Astar, optionally its derivative.

    Uses exactly Astar = 2 sum(mu.T @ mu) and the derivative in mechanismODE.
    Local panel assembly avoids creating full-cell selectors at every ODE step.
    """
    y = coordinates(y, 3).ravel()
    maps = panel_maps(panels, len(y)//3) if maps is None else maps
    speed = None if velocity is None else np.asarray(velocity, dtype=float).reshape(y.shape)
    k = np.zeros((len(y), len(y)))
    kdot = np.zeros_like(k) if speed is not None else None
    for dofs, selectors in maps:
        centered = selectors @ y[dofs]
        crosses = np.array([cross_matrix(v) for v in centered])
        h = symmetric(sum(a.T @ a for a in crosses))
        t = sum(a.T @ d for a, d in zip(crosses, selectors))
        try:
            omega = np.linalg.solve(h, t)
        except np.linalg.LinAlgError as exc:
            raise ValueError("A panel is collinear or collapsed; its rotational energy is singular") from exc
        mu = selectors - crosses @ omega
        block = 2 * sum(m.T @ m for m in mu)
        k[np.ix_(dofs, dofs)] += block
        if speed is not None:
            ucrosses = np.array([cross_matrix(v) for v in selectors @ speed[dofs]])
            hdot = sum(b.T @ a + a.T @ b for a, b in zip(crosses, ucrosses))
            tdot = sum(b.T @ d for b, d in zip(ucrosses, selectors))
            blockdot = 2 * (omega.T @ hdot @ omega - tdot.T @ omega - omega.T @ tdot)
            kdot[np.ix_(dofs, dofs)] += symmetric(blockdot)
    return symmetric(k) if speed is None else (symmetric(k), symmetric(kdot))


def condensed_stiffness(k, x_map, null_basis):
    """Return (C, P, GH), using a linear solve rather than a pseudoinverse."""
    gh = symmetric(null_basis.T @ k @ null_basis)
    p = np.eye(len(k)) - null_basis @ np.linalg.solve(gh, null_basis.T @ k)
    c = symmetric(x_map.T @ p.T @ k @ p @ x_map)
    return c, p, gh


def effective_c(y, x_map, null_basis, bars):
    """Python equivalent of effectiveC; returns (C, P)."""
    c, p, _ = condensed_stiffness(bar_stiffness(y, bars), x_map, null_basis)
    return c, p


def origami_membrane_stiffness(y, panels, constraints, x_map):
    """Python equivalent of origamiMembraneStiffness; returns (C, P, GH)."""
    return condensed_stiffness(panel_stiffness(y, panels), x_map, null_space(constraints))
