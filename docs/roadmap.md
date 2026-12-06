# Roadmap

The aim is to run torch-piazzi's MGH and BAL benchmarks in C++ with Ceres and other optimisers, and to produce run records that can be compared with torch-piazzi's own (`python -m piazzi.benchmark run --out report.json`).

## 1. Scaffold (done)

- CMake project with prebuilt-or-fetched dependencies, the `piazzibench` library and CLI, doctest tests, CI (Ubuntu with clang-tidy and ASan, macOS, Windows, all with prebuilt dependencies), cpplint, and the `@claude` bot.
- `piazzibench hello`: Ceres' hello world, returning a `SolveReport` as JSON.

## 1b. A generic problem and Ipopt (done)

- `LeastSquaresProblem`: residuals and Jacobian from a single functor templated on the scalar type (Ceres' `Jet` for the derivatives), consumed by every back end; a `CountingEvaluator` that counts `n_fun` and `n_jac` for solvers that do not count their own; `solve(problem, "ceres.lm" | "ipopt.lbfgs")`.
- Ipopt behind `PIAZZIBENCH_WITH_IPOPT` (prebuilt only, `AUTO` by default), with a limited-memory Hessian approximation: Ipopt gets the cost and its gradient, no Hessian.

## 2. MGH problems (done)

Port `src/piazzi/benchmark/_mgh.py` of torch-piazzi: the 35 Moré-Garbow-Hillstrom least-squares problems with their three starting points (`x0`, `10 x0`, `100 x0`), Gay's bounds for the ten bounded variants (`mgh.pb3:bounded`, ...), and the known optima.

- Each problem as a `LeastSquaresProblem` (residuals templated on the scalar type, starting points, bounds), plus its known optimum, and a registry by canonical name with torch-piazzi's aliases. Problems whose size is chosen at run time need a dynamic-size counterpart of `detail::AutoDiffProblem`.
- Scoring in correct digits against the known optimum, as torch-piazzi does (4 digits counts as solved, as in Ceres' own MGH test).
- Tests: the cost at each starting point and at the optimum, against values printed by torch-piazzi.

Done as `get_problem` / `list_problems` (`benchmark.hpp`), with `scipy.rosen` (problem 1, alias `mgh.pb1`). `detail::AutoDiffProblem` now takes its sizes at run time, with Jets of 8 derivatives seeded in passes, and each problem is an entry of a table (`src/mgh.cpp`) with its residuals as a template lambda. `tests/mgh_reference.hpp`, generated from torch-piazzi by `scripts/mgh_reference.py`, checks 90 variants: sizes, starts, bounds, optima, and |r|^2 and its gradient. `solve(problem, solver, options, x0)` runs from any of the starts. Left for step 3: Ceres' tolerances in `SolverOptions` (its MGH example sets them to 1e-18).

## 3. Ceres runs and the benchmark CLI (in progress)

- Solver adapters for Ceres: trust-region Levenberg-Marquardt and dogleg (traditional and subspace), line-search methods (L-BFGS, BFGS, nonlinear CG), with and without bounds.
- `piazzibench list` and `piazzibench run --problems mgh.* --solvers ceres.* --out report.json`.
- A stored baseline and a regression test (fast part in the default `ctest`, the rest labelled `slow`), as `tests/test_mgh_benchmark.py` does in torch-piazzi.

Done: `ceres.lm`, `ceres.dogleg`, `ceres.dogleg-subspace`, `ceres.lbfgs`, `ceres.bfgs` and `ceres.ncg`, with Ceres' tolerances in `SolverOptions` (Ipopt refuses them); `piazzibench list` and `piazzibench run`, with `--mgh-settings` for the settings of Ceres' MGH example, writing torch-piazzi's report format (`runner.hpp`). Next: the baseline and its regression test.

## 4. BAL (done)

Port `src/piazzi/benchmark/_bal.py`: the problem files in `data/downloads/` (listed in `data/README.md`), the camera model and SE(3)/SO(3) parameterisation that torch-piazzi uses, and the best known costs as reference.

- Ceres with `SPARSE_SCHUR` / `ITERATIVE_SCHUR` and Ceres manifolds, run on the same subset of problems as torch-piazzi's `slow` tier, with a `very_slow` tier for the large ones.

Done as the eight `bal.*` problems of torch-piazzi 235c2c0 (`src/bal.cpp`), each a `LeastSquaresProblem` that also describes itself as residual blocks (`ResidualBlocks`): one block of 2 residuals per observation, over the pose (16 values on SE(3), `Manifold::se3_left`, torch-piazzi's `SE3(side="left")`), the intrinsics and the point. Ceres gets one residual block per observation, an `AutoDiffManifold` per pose and `SPARSE_SCHUR` with the points eliminated first; its own counts of evaluations stay n_fun and n_jac. Runs are scored against the best known cost (12 digits at or below it), and `--bal-settings` gives torch-piazzi's budget of 100 iterations. The files are not downloaded on first use: CMake cannot decompress a bare `.bz2`, so they stay compressed and are read with libbz2, and `scripts/download_bal.cmake` downloads them. `tests/bal_reference.hpp` (from `scripts/bal_reference.py`) checks a tiny BAL problem (residuals, gradient), SE(3)'s plus and minus, and each problem's sizes and starting cost; `tests/test_bal_benchmark.cpp` is the slow regression test against `tests/bal_baseline.json`. `ipopt.lbfgs` runs it too, in a chart fixed at the start (torch-piazzi's `FixedAnchor`) with the gradient `J^T r` accumulated block by block (`CountingEvaluator` has no dense Jacobian for a problem with blocks). Left: `ITERATIVE_SCHUR` as another solver, and Ceres' multithreading (runs use one thread).

## 4b. Benchmark pages (in progress)

Publish the runs on GitHub Pages as torch-piazzi publishes its own (its Benchmarks page, https://cai4cai.ml/torch-piazzi/benchmark-reports.html).

Done: the report rows carry what torch-piazzi's renderer requires (`n_system`, `n_fun_grad`, `system_cost`, `parameters`, `nvar`), `piazzibench run --runner`, torch-piazzi's `report.js` vendored unchanged, `scripts/build_site.py` (a port of its `_report.py` and its `benchmark-reports` directive) building one panel per report of `docs/benchmarks/`, and `.github/workflows/pages.yml`, which deploys them from `main`. Next: a BAL report in the archive, and one page that sets a piazzibench report beside torch-piazzi's archived report of the same problems (solver names prefixed by project, profiles over the cases both ran), so that Ceres and piazzi's solvers are compared in one profile.

## 5. Other optimisers

Each behind a `PIAZZIBENCH_WITH_<NAME>` option, found prebuilt or fetched like Ceres (prebuilt only when the build is too heavy, as for Ipopt); Ipopt is in, and candidates include Eigen's `LevenbergMarquardt`, g2o, GTSAM, Theseus' C++ back end, and NLopt or LBFGS++ for the general minimisers.
