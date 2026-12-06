"""Write tests/bal_baseline.json from a report of `piazzibench run` on the BAL problems.

The baseline of tests/test_bal_benchmark.cpp, in the format of torch-piazzi's tests/bal_baseline.json: for each run
"solver|problem|start" (start counted from 1), the correct digits of its final cost against the best known cost,
floored to a tenth (lre), whether the solver reported convergence, and its evaluations (n_fun + n_jac). Runs that did
not happen (unsupported, exception) are left out. Only the standard library is needed:

    ./build/apps/piazzibench run -p 'bal.*' -s 'ceres.*' --bal-settings -o local_sandbox/bal.json
    python3 scripts/bal_baseline.py local_sandbox/bal.json > tests/bal_baseline.json

Review the diff before committing it: a run that got worse is a regression to fix, not a baseline to update.
"""

import json
import math
import sys


def main():
    report = json.load(open(sys.argv[1]))
    if not report["run"].get("bal_settings"):
        sys.exit("the report was not run with --bal-settings")
    runs = {}
    for row in report["runs"]:
        if row["status"] in ("unsupported", "exception"):
            continue
        key = f"{row['solver']}|{row['problem']}|{row['start'] + 1}"
        digits = row["digits"] if row["digits"] is not None else 0.0
        runs[key] = {"lre": math.floor(digits * 10) / 10, "converged": row["converged"],
                     "evals": row["n_fun"] + row["n_jac"]}
    # One run per line keeps the diff of a regenerated baseline readable, as in torch-piazzi.
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(runs.items())]
    print('{\n "runs": {\n' + ",\n".join(lines) + "\n }\n}")


if __name__ == "__main__":
    main()
