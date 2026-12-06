# Archived benchmark runs

The reports of `piazzibench run` that the
[benchmark pages](https://tvercaut.github.io/piazzicppoptimbench/) show, as
torch-piazzi archives its own in `docs/benchmarks/`: one directory per
piazzibench version (what `piazzibench --version` prints), with one report per
runner and preset in it, `<runner>.json` for the MGH settings and
`<runner>-bal.json` for the BAL settings. The pages offer every report here,
the version with the newest run first (the versions are commit hashes, which
have no order of their own); CI rebuilds and deploys them when `main` changes
(`.github/workflows/pages.yml`). Benchmarks never run in CI: the evaluation
counts depend on the machine, so a run is archived by committing its report.

## Archiving a run

A report names the commit it was run with, so archive only runs of a commit
that is on `main` (or that will reach it unchanged: a pull request that
archives a run of one of its own commits is merged with a merge commit, since
a rebase or a squash gives its commits other hashes). Run it from a clean
checkout of that commit, a worktree in `local_sandbox/` for instance (with no
local changes, so that the version does not end in `-dirty`), configured with `RelWithDebInfo` or
`Release`, and with a runner label that says which machine ran it, such as
`macos-arm64` or `linux-x86_64`:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build -j
V=$(./build/apps/piazzibench --version) && mkdir -p docs/benchmarks/$V
./build/apps/piazzibench run -p 'mgh.*' --mgh-settings --runner macos-arm64 -o docs/benchmarks/$V/macos-arm64.json
./build/apps/piazzibench run -p 'bal.*' --bal-settings --runner macos-arm64 -o docs/benchmarks/$V/macos-arm64-bal.json
```

The BAL run needs the BAL files (`cmake -P scripts/download_bal.cmake`) and
takes far longer. Its rows leave out the start and final parameter vectors
(`x0`, `x`), which would make the report hundreds of megabytes and which the
pages do not use (`--keep-x` puts them back, and `--no-x` leaves them out of MGH rows too). Look at the pages before committing the reports:

```bash
python3 scripts/build_site.py --out _site
python3 -m http.server -d _site
```

and open <http://localhost:8000>. `--reports` builds the pages from other
report files instead, to look at a run without archiving it.

## Reading a report

The pages draw each report with torch-piazzi's `report.js`
(`docs/site/vendor/torch-piazzi/`), and torch-piazzi's guide explains each
view: [Reading a report](https://cai4cai.ml/torch-piazzi/guide/benchmark.html#reading-a-report).
Here every solver gets residuals and Jacobians, so `n_fun_grad` is always 0 and
`n_system` is `n_jac`; the weighted measure
`n_fun + 2 n_fun_grad + w n_system` weighs a Jacobian as `w = 1 + n` residual
evaluations for a dense problem with `n` variables (Ceres' `Jet`s carry `n`
derivatives) and `w = 1 + 12` for a bundle adjustment (a pose, the intrinsics
and a point per observation), as torch-piazzi weighs its own.
