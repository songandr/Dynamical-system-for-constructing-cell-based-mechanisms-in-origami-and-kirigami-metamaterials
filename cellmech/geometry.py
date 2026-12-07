"""Geometry maps. Coordinates are node-major; connectivity is zero-based."""

import numpy as np


def coordinates(x, dim):
    """Accept a flat coordinate vector or an (n_nodes, dim) array."""
    a = np.asarray(x, dtype=float)
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    if a.ndim == 2 and a.shape[1] != dim:
        raise ValueError(f"Coordinates must have {dim} columns")
    if a.ndim not in (1, 2) or a.size == 0 or a.size % dim:
        raise ValueError(f"Coordinates must contain a positive multiple of {dim} values")
    if not np.all(np.isfinite(a)):
        raise ValueError("Coordinates must be finite")
    return a.reshape(-1, dim)


def indices(values, n, width=None):
    """Validate integer, zero-based node indices without silently truncating."""
    a = np.asarray(values)
    if a.size == 0:
        if width is not None:
            return np.empty((0, width), dtype=int)
        return np.empty(0, dtype=int)
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError("Node indices must be integers (Python uses zero-based indices)")
    if width is not None and (a.ndim != 2 or a.shape[1] != width):
        raise ValueError(f"Expected an (m, {width}) index array")
    if np.any(a < 0) or np.any(a >= n):
        raise ValueError(f"Node indices must lie in [0, {n - 1}]")
    return a.astype(int, copy=False)


def construct_x(x, dim):
    """Port of constructX; 3D includes the fourth, out-of-plane column.

    Mechanism evolution uses only the first three columns for either dimension.
    The third strain component is engineering shear, hence factors of one half.
    """
    points = coordinates(x, dim)
    result = np.zeros((points.size, 3 if dim == 2 else 4))
    result[0::dim, 0] = points[:, 0]
    result[1::dim, 1] = points[:, 1]
    result[0::dim, 2] = points[:, 1] / 2
    result[1::dim, 2] = points[:, 0] / 2
    if dim == 3:
        result[2::3, 3] = points[:, 2]
    return result


def construct_chi2d(x):
    points = coordinates(x, 2)
    return np.eye(points.size).reshape(len(points), 2, points.size)


def construct_chi(y):
    points = coordinates(y, 3)
    n = len(points)
    chi = np.eye(points.size).reshape(n, 3, points.size)
    chihat = np.zeros((n, 3, 2 * n))
    for k in range(n):
        chihat[k, :2, 2*k:2*k+2] = np.eye(2)
    return chi, chihat


def calc_matrix_sum_y(chi, panel):
    chi = np.asarray(chi, dtype=float)
    return chi[indices(panel, len(chi))].sum(axis=0)


def periodicity_matrix(pairs, num_nodes, dim):
    """Constrain periodic corrections and anchor node zero, as in MATLAB."""
    if dim not in (2, 3) or not isinstance(num_nodes, (int, np.integer)) or num_nodes < 1:
        raise ValueError("Expected a positive node count and dim=2 or dim=3")
    pairs = indices(pairs, num_nodes, 2)
    result = np.zeros((dim * (len(pairs) + 1), dim * num_nodes))
    for k, (i, j) in enumerate(pairs):
        rows = slice(dim*k, dim*(k+1))
        # Addition also handles a self-pair correctly (a zero constraint).
        result[rows, dim*i:dim*(i+1)] -= np.eye(dim)
        result[rows, dim*j:dim*(j+1)] += np.eye(dim)
    result[-dim:, :dim] = np.eye(dim)
    return result


def parallelogram_origami(n, vec):
    """Return (x, panels, bars, periodic_pairs) in MATLAB's snake ordering.

    n must be positive and even; vec has shape (3, 2*n), one edge per column.
    x is flat; all returned connectivity uses zero-based indices.
    """
    if not isinstance(n, (int, np.integer)) or n < 2 or n % 2:
        raise ValueError("n must be a positive even integer")
    vec = np.asarray(vec, dtype=float)
    if vec.shape != (3, 2*n) or not np.all(np.isfinite(vec)):
        raise ValueError("vec must be a finite (3, 2*n) array")
    size = n + 1

    def label(r, c):
        return r*size + c if r % 2 == 0 else (r+1)*size - c - 1

    horizontal = np.column_stack((np.zeros(3), np.cumsum(vec[:, :n], axis=1)))
    vertical = np.column_stack((np.zeros(3), np.cumsum(vec[:, n:], axis=1)))
    points = np.empty((size*size, 3))
    panels = [None] * (n*n)
    for r in range(size):
        for c in range(size):
            points[label(r, c)] = horizontal[:, c] + vertical[:, r]
    for r in range(n):
        for c in range(n):
            j = r*n + c if r % 2 == 0 else (r+1)*n - c - 1
            panels[j] = np.sort([label(r, c), label(r, c+1),
                                 label(r+1, c+1), label(r+1, c)])
    bars = [[i, i+1] for i in range(size*size - 1)]
    for r in range(n):
        columns = range(n) if r % 2 == 0 else range(1, n+1)
        bars.extend([label(r, c), label(r+1, c)] for c in columns)
    pairs = [[label(r, 0), label(r, n)] for r in range(size)]
    pairs.extend([label(0, c), label(n, c)] for c in range(n))
    return points.ravel(), tuple(panels), np.array(bars), np.array(pairs)
