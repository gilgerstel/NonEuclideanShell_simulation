# Optimizer benchmarks

Development checkpoint: December 2026. Values below are recorded from the
local simulation experiments, not newly rerun tests. Times are wall-clock
measurements on the same development Mac; they include initialization and
Hessian calculations when used. They are not general performance guarantees.

## Third-form sign selection and mesh refinement

Free rectangular sheet, `Y=1`, `nu=0.3`, `h=0.1`, reference metric identity,
reference second form zero, reference third form diag(1,0), third-form
prefactor 1e-4, connection energy disabled. The low-curvature initial seed has
magnitude 0.3.

| Faces | Method | Final energy | Time (s) | Strict gradient convergence |
|---:|---|---:|---:|---|
| 230 | BFGS2 (initial experiment, without later projection/restarts) | 7.5122543194e-5 | 65.8 | No |
| 230 | Coarse + BFGS2 | 5.7836107086e-5 | 46.54 | No |
| 462 | BFGS2 with projection and restarts | 6.6901333371e-5 | 628.293 | No |
| 462 | Coarse + BFGS2 | 5.7779949008e-5 | 151.599 | No |

The ordinary BFGS result on the original mesh stayed near the same energy
after adding projection and restarts (7.5122542985e-5). Its local Hessian and
directional energy tests supported local stability. The refined higher-energy
state was not independently Hessian-tested. The coarse results differ by about
0.097% in energy across the two mesh sizes; this is encouraging but does not
establish continuum convergence.

Opposite-sign coarse runs on the original mesh produced equal energies and
matching first/third fundamental forms and opposite second fundamental forms
to the reported output precision. A separate larger-curvature-seed run
reached 5.7836106885e-5 and satisfied the gradient criterion. Classical
second-form runs from either seed selected the preferred curvature sign.

## Incompatible classical reference forms

Free sheet with reference first and second forms both identity, 125 vertices,
218 faces; third-form and connection terms disabled.

| Thickness | Method | Final energy | Time (s) | Strict convergence |
|---:|---|---:|---:|---|
| 0.1 | BFGS2 | 2.5896440319e-5 | 45.771 | Yes |
| 0.1 | Coarse + BFGS2 | 2.5896438883e-5 | 85.446 | Yes |

### Thin sheet (h=0.02)

All methods start from the same initial geometry and physical parameters.
The original gradient norm was 9.4002793706e-5, giving a stopping threshold
of 9.4002793706e-10.

| Method | Final energy | Gradient norm | Unrestricted iterations/attempts | Time (s) |
|---|---:|---:|---:|---:|
| BFGS2 | 4.6774588792e-7 | 9.8430e-7* | 3000 | 188.276 |
| Coarse + BFGS2 | 4.1000593600e-7 | 3.3574e-8* | 3000 | 249.138 |
| Coarse + fixed spectral BFGS2 | 4.0937898380e-7 | 3.9854690243e-7 | 417 | 124.977 |
| Coarse + adaptive spectral BFGS2 | 4.0747162324e-7 | 3.5142515838e-7 | 622 | 166.736 |
| Adaptive spectral + Armijo | 4.0687704923e-7 | 1.7111236803e-7 | 1208 | 212.946 |
| Adaptive + Armijo + Newton | 4.0626146150e-7 | 1.8634005283e-7 | 1214 | 372.249 |

* Last printed gradient at iteration 2900, not the final measured gradient.

None of the thin-sheet runs satisfied strict gradient convergence.
The Newton result is the lowest observed energy, not a proven global minimum.
Newton's six accepted steps reduced energy by about 0.151% relative to the
Armijo result, without improving the final gradient norm.

Directional audits found consistent combined/separate energy-gradient callbacks
and relative directional-derivative errors of order 1e-6 for tested small
steps. Valid energy-decreasing steps remained after GSL stagnation. These
checks do not establish gradient accuracy along every direction at every state.

The final geometries of all spectral/Armijo/Newton runs have not yet been
compared face by face. Small energy differences alone do not establish small
curvature or shape errors, particularly in soft modes.

## Planar connection-energy validation

32 vertices, 48 faces, thickness 0.01, connection eta=1, third-form energy off.
The initial energy was 1.5530876966e-3.

| Method | Final energy | Relative gradient | Time (s) |
|---|---:|---:|---:|
| BFGS2 | 1.1817224659e-4 | 9.1658788e-6 | 16.838 |
| Coarse + BFGS2 | 1.1817224224e-4 | 8.1736565e-6 | 25.595 |

Both passed strict gradient convergence. This is a planar connection test,
not a validation of coupled out-of-plane connection and bending behavior.

## Decisions

- Retain the conjugate-gradient driver and BFGS2 baseline for comparisons.
- Prefer coarse-to-fine initialization for difficult basin selection. It is
  not uniformly faster for all problems.
- Keep fixed spectral preconditioning as an optional experimental method;
  dense Hessian construction limits scalability.
- Archive adaptive refresh, Armijo, Newton, basin hopping and diagnostics.
  Their additional cost has not been justified as a default for the current
  physical research.
- Do not loosen the strict tolerance merely to relabel stagnated runs as
  converged. Use physical-observable agreement to justify approximate
  relaxation, and identify unresolved cases explicitly.
- Further optimizer development is deferred unless a specific research
  question requires it. This is not a claim of general optimizer robustness.
