# piazzicppoptimbench

[![CMake](https://github.com/tvercaut/piazzicppoptimbench/actions/workflows/cmake.yml/badge.svg)](https://github.com/tvercaut/piazzicppoptimbench/actions/workflows/cmake.yml)
[![lint](https://github.com/tvercaut/piazzicppoptimbench/actions/workflows/lint.yml/badge.svg)](https://github.com/tvercaut/piazzicppoptimbench/actions/workflows/lint.yml)
[![Documentation](https://img.shields.io/badge/docs-website-blue)](https://tvercaut.github.io/piazzicppoptimbench/)

Piazzi optimiser benchmarking for C++ libraries: the Moré-Garbow-Hillstrom (MGH) and bundle adjustment (BAL) benchmarks of [torch-piazzi](https://github.com/cai4cai/torch-piazzi), ported to C++ to run with [Ceres Solver](http://ceres-solver.org), [Ipopt](https://github.com/coin-or/Ipopt) and other optimisers, with the same problems, scoring and JSON run records.

**📖 Documentation and benchmark reports: <https://tvercaut.github.io/piazzicppoptimbench/>**: which solver solves which problem, at what cost, with performance and data profiles ([details below](#benchmark-pages)).

**Status:** early. The library has torch-piazzi's 35 Moré-Garbow-Hillstrom problems (`get_problem("mgh.pb12")`, with Gay's bounded variants) and its eight BAL bundle adjustment problems (`get_problem("bal.ladybug_49")`, on SE(3)), and `piazzibench run` runs them with Ceres' trust-region and line-search methods or Ipopt and writes a JSON report in torch-piazzi's format. A stored baseline for MGH is next (see the [roadmap](docs/roadmap.md)).

## Building

Requires CMake 3.28 or later and a C++23 compiler. Dependencies ([Ceres Solver](http://ceres-solver.org) and Eigen, [bzip2](https://sourceware.org/bzip2/) (in the macOS SDK), [CLI11](https://github.com/CLIUtils/CLI11), [nlohmann/json](https://github.com/nlohmann/json), [spdlog](https://github.com/gabime/spdlog) and [doctest](https://github.com/doctest/doctest)) are taken from a prebuilt install when CMake finds one, and fetched and built otherwise. Building Ceres from source takes several minutes and gives a minimal build (no SuiteSparse), so install it prebuilt:

```bash
brew install ceres-solver tbb nlohmann-json cli11 spdlog doctest   # macOS
```

```bash
sudo apt-get install libceres-dev libbz2-dev nlohmann-json3-dev libcli11-dev doctest-dev   # Debian/Ubuntu
```

(Ubuntu 24.04's spdlog is too old for C++23 with clang, so spdlog is fetched there; it builds in seconds.)

Then:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The tests on BAL's own problems use their files when they are downloaded (see below) and are skipped otherwise. The BAL regression benchmark against `tests/bal_baseline.json` is slow, so it is built only with `-DPIAZZIBENCH_SLOW_TESTS=ON`, and run with `ctest --test-dir build -L '^slow$'` (under a minute) or `-L very_slow` (the three large problems, a few minutes); `-L slow` alone, a regular expression, runs both.

A prebuilt install elsewhere (conda, vcpkg, your own) is found through `-DCMAKE_PREFIX_PATH=...`.

### Ipopt (optional)

The `ipopt.*` solvers use [Ipopt](https://github.com/coin-or/Ipopt), which is never built from source here (it needs a Fortran compiler for its MUMPS linear solver). Install it prebuilt and CMake finds it with `pkg-config`:

```bash
brew install ipopt                                     # macOS
```

```bash
sudo apt-get install coinor-libipopt-dev pkg-config    # Debian/Ubuntu
```

```bash
conda install -c conda-forge ipopt                     # conda (any OS)
```

`PIAZZIBENCH_WITH_IPOPT` is `AUTO` by default: an installed Ipopt is used when found, and the `ipopt.*` solvers are left out otherwise. Pass `-DPIAZZIBENCH_WITH_IPOPT=ON` to make a missing Ipopt an error, or `OFF` not to look for it. With Visual Studio, `ON` downloads the official Windows binaries of the Ipopt release instead (about 110 MB: one build for Debug and one for the other configurations).

### With Conan

[Conan](https://conan.io) 2 can provide every dependency instead, from Conan Center (`conanfile.txt`):

```bash
conan profile detect   # once
conan install . --output-folder=build-conan --build=missing -s build_type=Release -s compiler.cppstd=23
cmake --preset conan-release   # conan-default with Visual Studio
cmake --build --preset conan-release -j
ctest --preset conan-release --output-on-failure
```

Conan downloads prebuilt binaries when Conan Center has them for your compiler, and otherwise builds them once (`--build=missing`) and caches them in `~/.conan2`. The Conan Center Ceres is a minimal build (miniglog, no SuiteSparse).

## Usage

```bash
./build/apps/piazzibench hello --x0 -3
```

minimises `0.5 * (10 - x)^2` with Ceres' Levenberg-Marquardt solver and prints a JSON run record (`-o report.json` writes it to a file, `-v` shows the solver's progress). `--solver ipopt.lbfgs` runs Ipopt instead, with a limited-memory Hessian approximation; `--help` lists the solvers in your build.

To run the benchmark problems, and list them and the solvers:

```bash
./build/apps/piazzibench list problems --family mgh
./build/apps/piazzibench list solvers
./build/apps/piazzibench run -p 'mgh.*' -s 'ceres.*' --mgh-settings -o mgh.json
```

The BAL problems need their files, which git does not track: download them first into `data/downloads/` (see [data/README.md](data/README.md)), then run them with torch-piazzi's BAL settings (100 iterations):

```bash
cmake -P scripts/download_bal.cmake
./build/apps/piazzibench run -p 'bal.*' -s ceres.lm -s ceres.dogleg --bal-settings -o bal.json
```

A BAL problem reaches Ceres as one residual block per observation, with each camera pose on SE(3) (a Ceres manifold, as torch-piazzi's `SE3(side="left")`), and the trust-region methods solve it with the Schur complement (`SPARSE_SCHUR`, the points eliminated first). Its runs are scored against the best known cost, as in torch-piazzi. Ipopt gets it in a chart fixed at the starting point (tangent coordinates about it, as torch-piazzi's `FixedAnchor` for its scipy back ends) with the gradient accumulated block by block. Ceres' BFGS, which would need a dense matrix of the size of the problem, reports it as unsupported.

`run` takes problems and solvers by name or pattern (`-p` and `-s`, repeatable; every solver by default), runs each from its first three starts (`x0`, `10 x0` and `100 x0` for MGH; `--start` picks others) and writes a report with one row per run: the cost reached, its correct digits against the known optimum (4 count as solved, as in Ceres' MGH example), the evaluations by kind and why the run stopped. `--mgh-settings` uses the settings of Ceres' MGH example (tolerances at 1e-18, 1000 iterations, 5000 for the line searches); `--max-iter` overrides the budget, and `--runner` labels the machine in the report. Rows also hold the start and the point reached (`x0`, `x`), except for BAL problems, whose vectors would make a full report hundreds of megabytes (`--keep-x` keeps them, `--no-x` leaves them out of every row, and the report's `run` metadata records the choice). The run of `hello` above prints:

```json
{
  "converged": true,
  "final_cost": 9.38638582785199e-16,
  "initial_cost": 84.5,
  "iterations": 2,
  "message": "Parameter tolerance reached. Relative step_norm: 4.332708e-09 <= 1.000000e-08.",
  "n_fun": 3,
  "n_jac": 3,
  "problem": "toy.hello",
  "solver": "ceres.lm",
  "wall_time_s": 8.5e-05,
  "x": [9.999999956672443],
  "x0": [-3.0]
}
```

## Benchmark pages

The archived runs are published at <https://tvercaut.github.io/piazzicppoptimbench/>, drawn with torch-piazzi's own report script so that they read like its [Benchmarks page](https://cai4cai.ml/torch-piazzi/benchmark-reports.html): which solver solves which problem, at what cost, and performance and data profiles. The reports are committed in [docs/benchmarks/](docs/benchmarks/README.md), which says how to archive a run and look at the pages locally (`python3 scripts/build_site.py --out _site`).

## Contributing

See [AGENTS.md](AGENTS.md) (for people and AI agents alike) and [docs/contributing.md](docs/contributing.md), which also explains the `@claude` bot.

## Licence

[Apache 2.0](LICENSE).
