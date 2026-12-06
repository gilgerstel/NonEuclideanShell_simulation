# NonEuclideanShell_simulation — third-form branch

Research extension of the original non-Euclidean shell simulator:
https://github.com/yaelc26/NonEuclideanShell_simulation

The branch supports classical stretching and bending, reference third-fundamental-form
energy, and connection energy. The recent optimization experiments do not change
the elastic energy functional.

## Environment and building

The benchmark environment was macOS (Apple silicon), a Conda environment named
`shell-sim`, Clang with C++17 support, and GSL 2.8. Python scripts use NumPy,
Matplotlib, SymPy and MeshPy as needed.

From the repository root, activate the environment and compile a chosen driver:

```bash
conda activate shell-sim
clang++ -std=c++17 -I. RunShell_coarse.cpp NonEuclideanShell.cpp mathexpr.cpp \
    $(gsl-config --cflags --libs) \
    -Wl,-rpath,$CONDA_PREFIX/lib -o RunShell_coarse
```

Use the same build command with the corresponding source and executable names
for the other drivers.

| Driver | Method | Intended use |
|---|---|---|
| `RunShell.cpp` | Fletcher–Reeves conjugate gradient | Original driver, with current shared shell library |
| `RunShell_bfgs.cpp` | BFGS2 with restarts | Unrestricted baseline |
| `RunShell_coarse.cpp` | Cubic/quintic reduced initialization, then BFGS2 | Preferred for difficult basin selection |
| `RunShell_preconditioned.cpp` | Coarse initialization, then fixed spectral BFGS2 | Optional experimental method for ill-conditioned problems |

These are separate executables; there is not yet a unified runtime optimizer
selector. The reduced and spectral paths are used for supported setups without
continuation adjustments. Rigid-body gradient projection is applied only to
completely free meshes.

## Running

Run from the repository root, supplying a generated input file on standard input:

```bash
./RunShell_coarse < cbar_coarse_output/cbar_positive_flat_start/run_input_cbar_positive_flat_start.txt
```

The example assumes that the corresponding experiment inputs have already been
generated (see `cbar_coarse_test.py`). Read the experiment generator before
running it again: a simulation may overwrite its own output files. Copy inputs
and their referenced mesh files into a separate directory for comparative runs.

`generate_inputs.py` and the test/sweep scripts describe the input format and
physical settings. The generators and analysis scripts remain at the root to
preserve their existing relative paths. Generated output directories and
executables are ignored by Git; the scripts, not their generated output, are
versioned here.

## Diagnostics and archived experiments

`experiments/optimizer/` preserves the adaptive spectral, Armijo, Newton,
basin-hopping, Hessian and gradient diagnostic drivers. They can be built from
the root with `-I.`, e.g.:

```bash
clang++ -std=c++17 -I. experiments/optimizer/RunShell_newton.cpp \
    NonEuclideanShell.cpp mathexpr.cpp $(gsl-config --cflags --libs) \
    -Wl,-rpath,$CONDA_PREFIX/lib -o RunShell_newton
```

These are research experiments, not recommended default solvers.
`experiments/visualization/` contains superseded plotting scripts. The preferred
plotting scripts remain `make_coarse_sign_selection_figures.py` and
`make_sign_selection_figures_fixed_reference.py`.

## Convergence and limitations

The default gradient threshold is
`max(1e-12, 1e-5 * initial_gradient_norm)`, evaluated in the original nodal
coordinates (with rigid-body projection for free shells). Coarse initialization
does not reset the reference gradient norm. A GSL `ENOPROG` status, an exhausted
iteration budget, or a small change in energy is not proof of equilibrium.
Retain termination information and compare physical observables before
treating an unconverged configuration as an approximately relaxed solution.

See [OPTIMIZER_BENCHMARKS.md](OPTIMIZER_BENCHMARKS.md) for the observed benchmark
results and rationale for freezing optimizer development.
