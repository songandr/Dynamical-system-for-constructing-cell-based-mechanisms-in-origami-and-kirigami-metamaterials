"""Snapshots, tessellations, animations, and numerical diagnostic plots."""

import numpy as np


def plot_configuration(model, y=None, *, ax=None, tiles=1, labels=False):
    import matplotlib.pyplot as plt

    if not isinstance(tiles, (int, np.integer)) or tiles < 1:
        raise ValueError("tiles must be a positive integer")
    if ax is None:
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111, projection="3d" if model.dim == 3 else None)
    points = (model.x if y is None else np.asarray(y)).reshape(-1, model.dim)
    lattice = None if tiles == 1 else model.lattice(points)
    all_points = []
    for i in range(tiles):
        for j in range(tiles):
            tiled = points if lattice is None else points + lattice @ [i, j]
            all_points.append(tiled)
            for a, b in model.bars:
                ax.plot(*tiled[[a,b]].T, color="#3265a8", linewidth=1.5)
            ax.scatter(*tiled.T, c="#ce4a45", s=12, depthshade=False) if model.dim == 3 else ax.scatter(*tiled.T, c="#ce4a45", s=12)
    if labels:
        for i, point in enumerate(points):
            ax.text(*point, str(i), fontsize=8)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if model.dim == 3:
        extent = np.ptp(np.concatenate(all_points), axis=0)
        ax.set_box_aspect(np.maximum(extent, max(extent.max(), 1.)*.05))
        ax.set_zlabel("z")
    else:
        ax.set_aspect("equal", adjustable="box")
    return ax


def plot_snapshots(model, result, *, count=5, tiles=1):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(3.4*count, 3.5), layout="constrained")
    times = np.linspace(result.t[0], result.t[-1], count)
    states = result.sol(times)
    lower, upper = _trajectory_bounds(model, states, tiles)
    for index, (t, q) in enumerate(zip(times, states.T), 1):
        ax = fig.add_subplot(1, count, index, projection="3d" if model.dim == 3 else None)
        plot_configuration(model, q[6:], ax=ax, tiles=tiles)
        _fixed_limits(ax, model.dim, lower, upper)
        ax.tick_params(labelsize=7, pad=0)
        ax.set_title(f"t = {t:.3f}")
    return fig


def plot_diagnostics(result, values):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for i in range(3):
        axes[0,0].plot(result.t, values["eigenvalues"][:,i], label=f"λ{i+1}")
    axes[0,0].set_ylabel("Membrane stiffness")
    axes[0,0].legend()
    gh = values["gh_min"]
    if np.any(np.isfinite(gh)):
        axes[0,1].semilogy(result.t, np.maximum(gh, 1e-17))
    else:
        axes[0,1].text(.5, .5, "No unconstrained periodic corrections", ha="center", transform=axes[0,1].transAxes)
    axes[0,1].set_ylabel("Minimum GH eigenvalue")
    for key, label in (("eigen_residual", "Eigenpair"), ("norm_residual", "Strain norm"),
                        ("periodicity_residual", "Periodicity")):
        axes[1,0].semilogy(result.t, np.maximum(values[key], 1e-17), label=label)
    axes[1,0].set_ylabel("Residual")
    axes[1,0].legend()
    axes[1,1].semilogy(result.t, np.maximum(values["max_relative_length_error"], 1e-17))
    axes[1,1].set_ylabel("Maximum relative distance change")
    for ax in axes.flat:
        ax.set_xlabel("Time")
        ax.grid(alpha=.2)
    return fig


def _trajectory_bounds(model, states, tiles):
    all_points = []
    for q in states.T:
        points = q[6:].reshape(-1, model.dim)
        lattice = None if tiles == 1 else model.lattice(q[6:])
        for i in range(tiles):
            for j in range(tiles):
                all_points.append(points if lattice is None else points + lattice @ [i,j])
    all_points = np.concatenate(all_points)
    lower, upper = all_points.min(axis=0), all_points.max(axis=0)
    padding = max(np.max(upper-lower)*.08, .01)
    return lower-padding, upper+padding


def _fixed_limits(ax, dim, lower, upper):
    setters = (ax.set_xlim, ax.set_ylim, getattr(ax, "set_zlim", None))
    for d in range(dim):
        setters[d](lower[d], upper[d])
    if dim == 3:
        ax.set_box_aspect(upper-lower)


def animate_mechanism(model, result, *, frames=120, interval=30, tiles=1):
    """Return FuncAnimation; keep the returned object alive or call .save()."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111, projection="3d" if model.dim == 3 else None)
    times = np.linspace(result.t[0], result.t[-1], frames)
    states = result.sol(times)
    # Fixed limits and aspect across frames make geometric motion comparable.
    lower, upper = _trajectory_bounds(model, states, tiles)

    def update(k):
        ax.clear()
        plot_configuration(model, states[6:, k], ax=ax, tiles=tiles)
        _fixed_limits(ax, model.dim, lower, upper)
        ax.set_title(f"t = {times[k]:.3f}")
        return tuple(ax.lines)

    return FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)


def plot_perturbation(scan, *, tol=1e-14):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    cmap = LinearSegmentedColormap.from_list("gh", ["#0040cc", "#fafafa", "#cc0000"])
    cmap = cmap.with_extremes(bad="#777777")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, values, title in zip(axes, (scan.lambda_min, scan.lambda_second),
                                  ("Minimum GH eigenvalue", "Second GH eigenvalue")):
        positive = values[np.isfinite(values) & (values > tol)]
        lower = float(positive.min()) if positive.size else tol
        upper = max(float(positive.max()) if positive.size else 1., lower*1.01)
        data = np.ma.masked_invalid(np.maximum(values, lower))
        mesh = ax.pcolormesh(scan.delta_x, scan.delta_y, data, shading="auto", cmap=cmap,
                             norm=LogNorm(vmin=lower, vmax=upper))
        ax.set_aspect("equal")
        ax.set_xlabel("Center shift δx")
        ax.set_ylabel("Center shift δy")
        ax.set_title(title)
        fig.colorbar(mesh, ax=ax)
    return fig
