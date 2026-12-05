# Roadmap

The aim is to run torch-piazzi's MGH and BAL benchmarks in C++ with Ceres and other optimisers, and to produce run records that can be compared with torch-piazzi's own (`python -m piazzi.benchmark run --out report.json`).

## 1. Scaffold (done)

- CMake project with prebuilt-or-fetched dependencies, the `piazzibench` library and CLI, doctest tests, CI (Ubuntu with clang-tidy and ASan, macOS, Windows, all with prebuilt dependencies), cpplint, and the `@claude` bot.
- `piazzibench hello`: Ceres' hello world, returning a `SolveReport` as JSON.

## 2. MGH problems

Port `src/piazzi/benchmark/_mgh.py` of torch-piazzi: the 35 Moré-Garbow-Hillstrom least-squares problems with their three starting points (`x0`, `10 x0`, `100 x0`), Gay's bounds for the ten bounded variants (`mgh.pb3:bounded`, ...), and the known optima.

- A problem interface (number of residuals and parameters, residuals templated on the scalar type so that Ceres' `AutoDiffCostFunction` and other back ends can use it, starting points, bounds, optimum) and a registry by canonical name with torch-piazzi's aliases.
- Scoring in correct digits against the known optimum, as torch-piazzi does (4 digits counts as solved, as in Ceres' own MGH test).
- Tests: the cost at each starting point and at the optimum, against values printed by torch-piazzi.

## 3. Ceres runs and the benchmark CLI

- Solver adapters for Ceres: trust-region Levenberg-Marquardt and dogleg (traditional and subspace), line-search methods (L-BFGS, BFGS, nonlinear CG), with and without bounds.
- `piazzibench list` and `piazzibench run --problems mgh.* --solvers ceres.* --out report.json`.
- A stored baseline and a regression test (fast part in the default `ctest`, the rest labelled `slow`), as `tests/test_mgh_benchmark.py` does in torch-piazzi.

## 4. BAL

Port `src/piazzi/benchmark/_bal.py`: download the problem files into `data/downloads/` on first use (listed in `data/README.md`), the camera model and SE(3)/SO(3) parameterisation that torch-piazzi uses, and the best known costs as reference.

- Ceres with `SPARSE_SCHUR` / `ITERATIVE_SCHUR` and Ceres manifolds, run on the same subset of problems as torch-piazzi's `slow` tier, with a `very_slow` tier for the large ones.

## 5. Other optimisers

Each behind a `PIAZZIBENCH_WITH_<NAME>` option, found prebuilt or fetched like Ceres; candidates include Eigen's `LevenbergMarquardt`, g2o, GTSAM, Theseus' C++ back end, and NLopt or LBFGS++ for the general minimisers.
