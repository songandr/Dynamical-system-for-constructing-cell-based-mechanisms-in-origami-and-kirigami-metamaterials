"""Command-line examples; output contains data, metadata, and optional figures."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dynamics import integrate
from .examples import NAMES, make_example
from .diagnostics import diagnostics
from .perturbation import scan_perturbed_square


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the eight mechanism examples")
    run = commands.add_parser("run", help="Integrate a mechanism example")
    run.add_argument("case", nargs="?", default="morph", help="Example name or number 1–8")
    run.add_argument("--duration", type=float)
    run.add_argument("--reverse", action=argparse.BooleanOptionalAction, default=None,
                     help="Override the example's direction flag")
    run.add_argument("--rtol", type=float, default=1e-7)
    run.add_argument("--atol", type=float, default=1e-9)
    run.add_argument("--events", choices=("gh", "combined", "none"), default="gh")
    run.add_argument("--gh-tol", type=float, default=1e-12)
    run.add_argument("--max-step", type=float, default=np.inf)
    run.add_argument("--require-zero-mode", action="store_true")
    run.add_argument("--n", type=int, default=6, help="Even grid size for random parallelogram")
    run.add_argument("--seed", type=int, default=3)
    run.add_argument("--morph-mode", choices=('miura', 'eggbox'),
                     help="Branch from the newer shared Morph transition reference")
    run.add_argument("--tiles", type=int, default=1)
    run.add_argument("--plot", action="store_true", help="Save snapshots and diagnostic PNGs")
    run.add_argument("--animate", action="store_true", help="Save a mechanism GIF")
    run.add_argument("--show", action="store_true", help="Open the generated plots")
    run.add_argument("--output", type=Path, default=Path("outputs"))
    scan = commands.add_parser("scan", help="Perturbed square GH eigenvalue study")
    scan.add_argument("--n", type=int, default=401)
    scan.add_argument("--plot", action="store_true")
    scan.add_argument("--show", action="store_true")
    scan.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    if args.command == "list":
        for i, name in NAMES.items():
            print(f"{i}: {name}")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.plot or args.show or getattr(args, "animate", False)) and not args.show:
        import matplotlib
        matplotlib.use("Agg")
    try:
        if args.command == "scan":
            result = scan_perturbed_square(args.n)
            path = args.output / "perturbed-square-scan.npz"
            np.savez_compressed(path, delta_x=result.delta_x, delta_y=result.delta_y,
                                lambda_min=result.lambda_min, lambda_second=result.lambda_second,
                                valid=result.valid)
            print(f"Saved {args.n}×{args.n} scan to {path}")
            if args.plot or args.show:
                from .plotting import plot_perturbation
                plot_perturbation(result).savefig(path.with_suffix(".png"), dpi=180)
        else:
            example = make_example(args.case, n=args.n, seed=args.seed, morph_mode=args.morph_mode)
            duration = example.duration if args.duration is None else args.duration
            reverse = example.reverse if args.reverse is None else args.reverse
            result = integrate(example.model, duration, reverse=reverse, rtol=args.rtol,
                atol=args.atol, events=args.events, gh_tol=args.gh_tol,
                max_step=args.max_step, require_zero_mode=args.require_zero_mode)
            values = diagnostics(example.model, result)
            path = args.output / example.name
            panels = example.model.panels
            sizes = [] if panels is None else [len(p) for p in panels]
            np.savez_compressed(path.with_suffix(".npz"), t=result.t, state=result.y.T,
                x=example.model.x, bars=example.model.bars,
                periodic_pairs=example.model.periodic_pairs,
                constraints=example.model.constraints,
                boundary_pairs=example.model.boundary_pairs,
                panel_nodes=np.array([], dtype=int) if panels is None else np.concatenate(panels),
                panel_offsets=np.r_[0, np.cumsum(sizes)], **values)
            info = {"example": example.name, "requested_duration": duration,
                "final_time": float(result.t[-1]), "reverse": bool(reverse),
                "rtol": args.rtol, "atol": args.atol, "events": args.events,
                "gh_tol": args.gh_tol, "psd_tol": 1e-12,
                "max_step": args.max_step if np.isfinite(args.max_step) else None,
                "require_zero_mode": args.require_zero_mode,
                "status": int(result.status), "message": result.message,
                "event_times": [] if result.t_events is None else [t.tolist() for t in result.t_events],
                "nfev": result.nfev, "n": args.n, "seed": args.seed, "morph_mode": args.morph_mode,
                "initial_strain": result.y[:3,0].tolist(),
                "initial_stiffness_eigenvalues": values["eigenvalues"][0].tolist(),
                "max_eigen_residual": float(values["eigen_residual"].max()),
                "max_norm_residual": float(values["norm_residual"].max()),
                "max_relative_length_error": float(values["max_relative_length_error"].max())}
            path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
            print(f"{example.name}: t={result.t[-1]:.6g}, {result.message}")
            print(f"Max relative distance change: {info['max_relative_length_error']:.3g}")
            print(f"Saved {path.with_suffix('.npz')} and {path.with_suffix('.json')}")
            if args.plot or args.show:
                from .plotting import plot_snapshots, plot_diagnostics
                plot_snapshots(example.model, result, tiles=args.tiles).savefig(
                    args.output / f"{example.name}-snapshots.png", dpi=180)
                plot_diagnostics(result, values).savefig(
                    args.output / f"{example.name}-diagnostics.png", dpi=180)
            if args.animate:
                from .plotting import animate_mechanism
                animation = animate_mechanism(example.model, result, tiles=args.tiles)
                animation.save(args.output / f"{example.name}.gif", writer="pillow", fps=30)
        if args.show:
            import matplotlib.pyplot as plt
            plt.show()
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
