# Python implementation

This repository now includes `cellmech`, a NumPy/SciPy/Matplotlib port of the
MATLAB code at commit `61c2306`. The original `.m` files are unchanged.
The package includes all eight reference configurations, bar and rigid-panel
stiffness, analytic stiffness derivatives, the mechanism ODE, terminal events,
diagnostics, snapshots, tessellation, GIF animation, and the perturbed-square
Guest–Hutchinson (GH) eigenvalue study.

## Install and run

Requires Python 3.11 or newer. From this repository directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m cellmech list
python -m cellmech run morph --plot
python -m cellmech run miura --plot --tiles 2 --animate
python -m cellmech run rotating-squares --duration 0.4 --plot
python -m cellmech run morph --morph-mode miura --plot --animate
python -m cellmech run morph --morph-mode eggbox --plot --animate
python -m cellmech scan --n 401 --plot
python -m pytest -q
```

Plots are saved without opening a window. Add `--show` for interactive figures.
`cellmech` is also available as a command after installation. On machines where
Matplotlib's default cache directory is not writable, set `MPLCONFIGDIR` to a
writable directory before running a plotting command.

The `outputs/` folder receives `.npz` data, `.json` run metadata, and requested
PNG/GIF files. Each example name uses a fixed output filename; choose a distinct
`--output` directory to keep multiple runs. Files include reference coordinates,
connectivity, constraints, initial strain, tolerances, event times, and residuals.

## Examples

| Number | Name | Reference cell | Default duration |
|---|---|---|---|
| 1 | `four-bar` | Four-bar parallelogram | 1 |
| 2 | `perturbed-square` | 2×2 lattice with shifted center | 1 |
| 3 | `rotating-squares` | Rigid rotating squares | 0.511 |
| 4 | `kagome` | Twisted Kagome lattice | 1.4 |
| 5 | `miura` | 2×2 Miura origami | 0.31 |
| 6 | `parallelogram` | Random 6×6 parallelogram origami | 0.5 |
| 7 | `eggbox` | 2×2 eggbox origami | 0.346 |
| 8 | `morph` | Morph origami | 1 |

Use a name or number. `make_example` also accepts geometry options: `center` for
case 2, `theta` for case 1, `xi` for case 3, `n` and `seed` for case 6,
`flattening` for cases 5 and 7, and `shear=True` for the alternate Miura state.
The CLI exposes `--n` and `--seed`; use the Python API for other geometry options.
For Morph, `--morph-mode miura` and `--morph-mode eggbox` use the same newer
transition reference with opposite initial eigenvectors, and save separate
`morph-miura` / `morph-eggbox` results. Omitting the flag preserves the older
GitHub initialization. The API equivalents are
`make_example('morph', morph_mode='miura')` and `morph_mode='eggbox'`.
See [EXPLORATION.md](EXPLORATION.md) for validation against the saved MATLAB
snapshots and the new non-planar candidate gallery.

Additional exploration drivers, run from the repository root:

```sh
python -m examples.morph_modes
python -m examples.explore_nonplanar
python -m examples.explore_uncut
python -m examples.optimize_polygons --first-order --output outputs/polygon-optimization
python -m examples.topology_catalogue --polygons outputs/polygon-optimization
python -m examples.explore_distributed --output outputs/distributed-search
python -m examples.explore_active_polygons --output outputs/active-polygons
```

The first compares both Morph modes from the transition reference. The second
screens mixed-panel membranes with apertures. The third tests cut-free quad
mechanisms and records locked pentagon/triangle and hexagon/triangle controls.
Both exploration drivers save inputs for optional verification with the original
MATLAB routines; detailed results and interpretation are in `EXPLORATION.md`.
The polygon optimization driver finds finite band-folding mechanisms on the
pentagon, hexagon, octagon and decagon mixed meshes. It also records rejected
eigenvalue-only candidates. The catalogue driver renders connectivity, panel
types and lattice vectors, and exports indexed SVGs and 3D connectivity JSON.
See [POLYGON_OPTIMIZATION.md](POLYGON_OPTIMIZATION.md) for verification and cited
literature. Its catalogue defaults read the dated earlier aperture-design run;
use `--exotics PATH` to select a different one.
The distributed-folding driver tests cut-free mixed-polygon refinements with
motion across both mesh directions and measures actual finite crease activity.
See [DISTRIBUTED_FOLDING.md](DISTRIBUTED_FOLDING.md) for results and the limitation
that the added corner seams remain inactive.
The active-polygon driver uses level-shifter chains instead of quad refinements
and requires every periodic seam to fold. It includes published pentagon and
hexagon benchmarks plus generated cells containing both larger panel types.
See [ACTIVE_POLYGON_MECHANISMS.md](ACTIVE_POLYGON_MECHANISMS.md).

## Python API

```python
from cellmech import make_example, integrate
from cellmech.diagnostics import diagnostics
from cellmech.plotting import plot_snapshots

case = make_example("morph")
solution = integrate(case.model, case.duration, reverse=case.reverse)
checks = diagnostics(case.model, solution)
print(checks["max_relative_length_error"].max())
plot_snapshots(case.model, solution, tiles=2).savefig("morph.png", dpi=180)
```

For a custom planar cell:

```python
import numpy as np
from cellmech import Mechanism, integrate

model = Mechanism(
    x=np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]),
    bars=np.array([[0, 1], [2, 3], [0, 3], [1, 2]]),
    periodic_pairs=np.array([[0, 1], [3, 2], [0, 3]]),
    boundary_pairs=np.array([[0, 1], [0, 3]]),
)
solution = integrate(model, duration=1., require_zero_mode=True)
```

For a 3D cell, supply `(n_nodes, 3)` coordinates and a `panels` sequence whose
entries contain each panel's node indices. `bars` then defines plotted edges and
bar-energy diagnostics; panel membership defines the rigidity energy. Supply
`boundary_pairs` for tessellation. A custom `constraints` matrix can override the
one constructed from `periodic_pairs`. Treat a constructed model's geometry and
topology as fixed; create another `Mechanism` after changing reference inputs so
the cached maps are rebuilt. See `examples/custom_cell.py` for a runnable example.

## MATLAB-to-Python conventions

| MATLAB | Python |
|---|---|
| Nodes `1, ..., I` | Nodes `0, ..., I-1`; subtract one when importing connectivity |
| `reshape(points', [], 1)` | `points.ravel()` for `(I, dim)` points |
| Column coordinate vectors | Flat one-dimensional arrays |
| `state(k,:)` | `solution.y[:,k]`; exported `.npz` uses `state[k,:]` |
| `null(L)` | `scipy.linalg.null_space(L)` |
| `A \ B` | `numpy.linalg.solve(A, B)` |
| `ode45` | `scipy.integrate.solve_ivp(method="RK45")` |
| `constructX` | `construct_x` |
| `construct_chi2D` | `construct_chi2d` |
| `calcMatrixSum_y` | `calc_matrix_sum_y` |
| `periodicityMatrix` | `periodicity_matrix` |
| `parallelogramOrigami` | `parallelogram_origami` |
| `barStiffness` | `bar_stiffness` |
| `effectiveC` | `effective_c`, returning `(C, P)` |
| `origamiMembraneStiffness` | `origami_membrane_stiffness`, returning `(C, P, GH)` |
| `mechanismODE` | `mechanism_ode` |

The state is `[e1, e2, e3, s1, s2, s3, y...]`, with engineering shear in the
third strain component and initial `s = [1, 1, 0]`. `construct_x(x, 3)` retains
MATLAB's four-column result; evolution uses its first three columns. The map X
is built from the reference positions and held fixed throughout integration.
Snake node/panel ordering, bar normalization, and the factor of two in the panel
Hessian are preserved. GH systems use ordinary linear solves, without silently
replacing them by pseudoinverses.

### Direction, random cells, and validity

Eigenvector signs from MATLAB and NumPy need not agree. Python makes the
largest-magnitude component of the initial minimum eigenvector positive before
applying `reverse`. Example direction flags use this convention; the eggbox flag
differs from the source to match the original MATLAB motion on the tested
installation after accounting for the eigenvector sign. The inherited
`flattening` option name does not guarantee decreasing overall height: for the
supplied eggbox geometry, height increases from 0.5 to approximately 0.587 over
the default interval in both MATLAB and Python.
`--reverse` / `--no-reverse` explicitly set this flag. To match a particular
MATLAB branch, pass the saved MATLAB vector as `integrate(..., e0=matlab_e0)`.
Normalize it consistently; `e0` is validated and normalized by the Python API.

The randomized example follows the same construction with NumPy's seeded normal
generator. It does **not** reproduce MATLAB's `rng(3, "twister")`/`normrnd` draws.
For direct comparisons, use identical saved coordinates in both implementations.
The default Python random cell has minimum stiffness approximately `0.09923` and
is not an exact zero-energy mechanism. Its default trajectory changes some panel
distances by about 13%. As in the MATLAB script, following the minimum mode is
permitted; Python emits a warning and reports geometric changes. Use
`require_zero_mode=True` or `--require-zero-mode` to reject such initial states.

Initial GH modes and a repeated minimum stiffness eigenvalue are rejected because
they make the governing linear solves singular. Rigidity diagnostics check every
pair of vertices within each panel, including diagonals. `bar_strains`,
`total_absolute_bar_strain`, and `bar_energy` reproduce the edge-based diagnostics;
`length_energy` includes panel diagonals and is only a geometric error measure.

### Integration and terminal events

Defaults match the active MATLAB integration: `rtol=1e-7`, `atol=1e-9`, and only
the GH terminal event. Set `events="combined"` or `--events combined` to enable
the MATLAB PSD/determinant event too; `events="none"` disables events. The GH
threshold defaults to `1e-12`. No rounding is applied to GH entries before taking
eigenvalues. A cell with an empty periodic correction space, such as the four-bar
example, has no GH stopping event.

Events are checked without inverting GH. Near a degeneracy, an RK45 trial stage
can still encounter an ill-conditioned operator before the event is bracketed.
Choose a larger `gh_tol`/`--gh-tol` or reduce `max_step`/`--max-step` to stop earlier
or resolve the approach. The PSD event is the source's proxy: determinant of the
planar lattice map, or minimum eigenvalue of the integrated stretch tensor for
origami. It does not check panel self-intersection or contact.

### Perturbation study

`scan_perturbed_square(401)` produces both GH eigenvalue maps, processing grid
rows without storing all 160,801 geometries. Arrays are `[y_index, x_index]`, ready
for plotting. Four shifts on the default grid collapse a bar; those entries are
marked invalid with NaN eigenvalues and appear gray. Zero modes appear at the low
end of the logarithmic color scale. This avoids passing undefined bar directions
to an eigensolver, as can happen in the original study.

## Validation

The automated suite checks geometry, snake topology, strain maps, projection
identities, bar and panel stiffness derivatives against central differences,
panel energies against an independent rigid-motion least-squares fit, all eight
default integrations, rigidity and eigenpair residuals, both terminal events,
convergence under tighter tolerances, perturbation-map values, and CLI plots/data.

On the tested environment (Python 3.14, NumPy 2.5.5, SciPy 1.18.1), all eight
examples reach their default final times. The seven deterministic examples have
maximum relative edge/panel-distance changes below `1.1e-7` at default tolerances.
The random example is evaluated as minimum-mode evolution, with its nonzero
initial stiffness explicitly reported.

Direct comparison was completed on December 6, 2026 using MATLAB R2026b Update 1.
All 16 function probes matched, with largest absolute difference `2.5e-14`.
Full trajectories for cases 1–5 were also compared at 501 shared times. Tightening
both solvers to `rtol=1e-10`, `atol=1e-12` reduced the largest coordinate difference
across those cases to `2.27e-8`; Miura's difference was `4.39e-9`.
See [MATLAB_COMPARISON.md](MATLAB_COMPARISON.md) for results and the direction
convention. To repeat the function-level comparison:

```sh
python -m validation.compare_matlab prepare
```

Then, from the repository root in MATLAB:

```matlab
addpath('validation');
export_matlab_reference
```

Finally:

```sh
python -m validation.compare_matlab compare
```

This checks 16 common probes (two states per example), comparing X, the full
stiffness K, effective C, projection P, GH eigenvalues, and the entire ODE right
hand side. The MATLAB helper exposes verbatim copies of the original script's
local functions in a temporary folder and calls the existing standalone helpers.
Shared coordinates and strain directions remove random-generator and eigenvector
sign ambiguity. This command is a function-level check. For full trajectories:

```sh
python -m validation.compare_trajectories prepare
```

Then in MATLAB:

```matlab
addpath('validation');
export_matlab_trajectories
```

And in Python:

```sh
python -m validation.compare_trajectories compare
```

The trajectory harness initializes geometry, topology, constraints and strain
maps independently using the original MATLAB source. It aligns initial strain
directions, integrates with MATLAB's original numerical routines, and compares
`deval` against SciPy dense output. Adaptive time grids need not be identical.
The explicit comparison budget is separate from each solver's local error
tolerances. Use `prepare --rtol ... --atol ... --directory ...` and pass the same
directory to `export_matlab_trajectories(directory)` to repeat at tighter tolerances.
