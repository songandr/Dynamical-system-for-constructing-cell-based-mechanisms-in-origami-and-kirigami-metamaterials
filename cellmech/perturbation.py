"""Guest–Hutchinson eigenvalue maps for the perturbed square lattice."""

from dataclasses import dataclass
import numpy as np

from .examples import make_example


@dataclass
class PerturbationScan:
    delta_x: np.ndarray
    delta_y: np.ndarray
    lambda_min: np.ndarray
    lambda_second: np.ndarray
    valid: np.ndarray


def scan_perturbed_square(n=401, *, bounds=(-1., 1.)):
    """Port perturbedSquareGHtests.m, processing one grid row at a time.

    Arrays use plotting order: [y_index, x_index]. At shifts that collapse a bar,
    valid is False and eigenvalues are NaN; these points have undefined energy.
    The scan does not attempt to invert GH, so symmetric cells are supported.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer at least two")
    if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("bounds must be a finite increasing pair")
    model = make_example(2, center=(0., 0.)).model
    axis = np.linspace(*bounds, n)
    nbar = len(model.bars)
    selectors = np.zeros((nbar, 2, model.x.size))
    for k, (i, j) in enumerate(model.bars):
        selectors[k, :, 2*i:2*i+2] = np.eye(2)
        selectors[k, :, 2*j:2*j+2] = -np.eye(2)
    reduced_maps = selectors @ model.null_basis
    eigs = np.empty((n, n, 2))
    valid = np.empty((n, n), dtype=bool)
    for row, dy in enumerate(axis):
        points = np.broadcast_to(model.x.reshape(9,2), (n,9,2)).copy()
        points[:,4,0] += axis
        points[:,4,1] += dy
        delta = points[:, model.bars[:,0]] - points[:, model.bars[:,1]]
        lengths = np.linalg.norm(delta, axis=2)
        valid[row] = np.all(lengths > np.finfo(float).eps, axis=1)
        normals = np.divide(delta, lengths[...,None], out=np.zeros_like(delta), where=lengths[...,None] > 0)
        reduced = np.einsum("sbd,bdk->sbk", normals, reduced_maps)
        gh = np.einsum("sbi,sbj->sij", reduced, reduced)
        eigs[row] = np.linalg.eigvalsh(gh)[:, :2]
    eigs[~valid] = np.nan
    return PerturbationScan(axis, axis.copy(), eigs[:,:,0], eigs[:,:,1], valid)
