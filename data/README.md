# Data

Benchmark datasets go into `data/downloads/`, which git ignores: nothing in it is committed, and you can delete it at any time (download again to get the files back). Every dataset that the code reads is listed here with its source, size and terms of use.

- **Downloading.** `piazzibench` does not download anything itself. Get the BAL files with

  ```bash
  cmake -P scripts/download_bal.cmake                                  # all eight
  cmake -DPROBLEMS="ladybug_49;dubrovnik_16" -P scripts/download_bal.cmake   # some
  ```

  which skips the files already there. A BAL problem whose file is missing says so (and this command) when it is asked for; `piazzibench run` reports it as a failure and runs the other problems.
- **Location.** `data/downloads/` of the source tree that `piazzibench` was built from, or the folder in the environment variable `PIAZZIBENCH_DATA_DIR` (both for `piazzibench` and for the download script). The files have the names and layout of torch-piazzi's (`bal/problem-<cameras>-<points>-pre.txt.bz2`), so `PIAZZIBENCH_DATA_DIR` can point to torch-piazzi's `data/downloads/` to share its downloads.

| Dataset | Used by | Source | Size | Terms |
|---|---|---|---:|---|
| `bal/problem-<cameras>-<points>-pre.txt.bz2`: the BAL problems of torch-piazzi's benchmark (Ladybug 49, 73 and 138, Trafalgar 21 and 50, Dubrovnik 16 and 88, Venice 52), kept compressed: `piazzibench` reads them with libbz2 | `bal.*` problems (`src/bal.cpp`), `tests/test_bal.cpp`, `tests/test_bal_benchmark.cpp`, `scripts/bal_reference.py` | [Bundle Adjustment in the Large](https://grail.cs.washington.edu/projects/bal/) (Agarwal, Snavely, Seitz and Szeliski, *Bundle Adjustment in the Large*, ECCV 2010), `https://grail.cs.washington.edu/projects/bal/data/<family>/problem-<cameras>-<points>-pre.txt.bz2` | 450 KB to 4.6 MB each, 14 MB in all | see the BAL page |
