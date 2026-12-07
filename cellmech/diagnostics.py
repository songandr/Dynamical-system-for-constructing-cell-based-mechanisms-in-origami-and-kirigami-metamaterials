"""Residuals and geometric invariants for an integrated trajectory."""

import numpy as np


def rigidity_pairs(model):
    """Panel diagonals as well as edges are needed to check panel rigidity."""
    if model.panels is None:
        return model.bars
    return np.array(sorted({tuple(sorted((int(i), int(j))))
                            for panel in model.panels for i in panel for j in panel if i != j}))


def diagnostics(model, result):
    """Return one array per quantity, with time along the first axis."""
    pairs = rigidity_pairs(model)
    x = model.x.reshape(-1, model.dim)
    lengths_0 = np.linalg.norm(x[pairs[:, 1]] - x[pairs[:, 0]], axis=1)
    bar_lengths_0 = np.linalg.norm(x[model.bars[:,1]] - x[model.bars[:,0]], axis=1)
    if np.any(lengths_0 == 0):
        raise ValueError("Rigidity diagnostics require distinct reference nodes")
    values = {name: [] for name in ("eigenvalues", "gh_min", "eigen_residual",
              "rayleigh_residual", "norm_residual", "eigenvector_error",
              "max_relative_length_error", "length_energy", "periodicity_residual",
              "bar_strains", "total_absolute_bar_strain", "bar_energy")}
    for q in result.y.T:
        e, s, y = q[:3], q[3:6], q[6:]
        c, _, gh = model.effective(y)
        eigs, vecs = np.linalg.eigh(c)
        eigvec = vecs[:, 0] * (1 if np.dot(vecs[:, 0], e) >= 0 else -1)
        points = y.reshape(-1, model.dim)
        lengths = np.linalg.norm(points[pairs[:, 1]] - points[pairs[:, 0]], axis=1)
        bar_lengths = np.linalg.norm(points[model.bars[:,1]] - points[model.bars[:,0]], axis=1)
        bar_strains = bar_lengths/bar_lengths_0-1
        values["eigenvalues"].append(eigs)
        values["gh_min"].append(np.linalg.eigvalsh(gh)[0] if gh.size else np.inf)
        values["eigen_residual"].append(np.linalg.norm(c @ e - eigs[0]*e))
        values["rayleigh_residual"].append(abs(e @ c @ e - eigs[0]))
        values["norm_residual"].append(abs(np.linalg.norm(e)-1))
        values["eigenvector_error"].append(np.linalg.norm(e-eigvec))
        values["max_relative_length_error"].append(np.max(np.abs(lengths/lengths_0-1)))
        values["length_energy"].append(.5 * np.sum((lengths-lengths_0)**2))
        values["bar_strains"].append(bar_strains)
        values["total_absolute_bar_strain"].append(np.abs(bar_strains).sum())
        values["bar_energy"].append(.5*np.sum((bar_lengths-bar_lengths_0)**2))
        correction = y - model.x - model.x_map @ (s - [1.,1.,0.])
        values["periodicity_residual"].append(np.linalg.norm(model.constraints @ correction))
    return {key: np.asarray(value) for key, value in values.items()}
