"""The x0 and x of the rows of `piazzibench run`: kept for MGH, left out of BAL's
unless --keep-x, and left out of MGH's with --no-x, as the report's "run"
metadata says.

    python3 tests/test_cli_keep_x.py path/to/piazzibench

The BAL checks need the BAL files (cmake -P scripts/download_bal.cmake); without
them the script says so and exits with 77, which CTest reports as skipped.
"""

import json
import os
import subprocess
import sys
import tempfile


def run(cli, out, *args, may_fail=False):
    """The report of a run. The tool exits with 1 when a problem could not be run (a BAL file is missing, say),
    which only `may_fail` allows: the report is written all the same."""
    done = subprocess.run([cli, "run", "-s", "ceres.lm", "--start", "0", "--max-iter", "1", *args, "-o", out],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=not may_fail)
    assert may_fail or done.returncode == 0
    with open(out) as f:
        return json.load(f)


def main():
    cli = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "report.json")

        report = run(cli, out, "-p", "mgh.pb4")
        row = report["runs"][0]
        assert len(row["x0"]) == 2 and len(row["x"]) == 2, row
        assert report["run"]["keep_x"] is None, report["run"]

        report = run(cli, out, "-p", "mgh.pb4", "--no-x")
        row = report["runs"][0]
        assert "x0" not in row and "x" not in row, row
        assert row["objective"] is not None
        assert report["run"]["keep_x"] is False, report["run"]

        report = run(cli, out, "-p", "bal.ladybug_49", "-p", "mgh.pb4", "--bal-settings",
                     may_fail=True)
        if report["failures"]:
            print("BAL data not available:", report["failures"])
            return 77
        bal, mgh = report["runs"]
        assert "x0" not in bal and "x" not in bal, list(bal)
        assert len(mgh["x"]) == 2, mgh

        report = run(cli, out, "-p", "bal.ladybug_49", "--bal-settings", "--keep-x")
        assert len(report["runs"][0]["x"]) > 1000
        assert report["run"]["keep_x"] is True, report["run"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
