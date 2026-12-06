"""Tests of scripts/build_site.py, which builds the benchmark pages: run by CTest (build_site.unit)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_site.py"
SPEC = importlib.util.spec_from_file_location("build_site", SCRIPT)
build_site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_site)


def report(runner="macos-arm64", date="2026-12-06T12:00:00Z", mgh=True, **row_changes):
    """A report with one run row, as piazzibench run writes it."""
    row = {
        "problem": "mgh.pb4",
        "solver": "ceres.lm",
        "parameters": {},
        "nvar": 2,
        "start": 0,
        "status": "converged",
        "solved": True,
        "converged": True,
        "objective": 0.0,
        "digits": 12.0,
        "n_fun_grad": 0,
        "n_fun": 10,
        "n_system": 9,
        "system_cost": 3.0,
        "elapsed_time": 1e-4,
        "message": "converged",
    }
    row.update(row_changes)
    row = {key: value for key, value in row.items() if value is not None}
    return {
        "schema_version": 1,
        "run": {"runner": runner, "date": date, "mgh_settings": mgh, "bal_settings": False},
        "problems": [],
        "runs": [row],
        "failures": [],
    }


class BuildSiteTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, relative, content):
        path = self.dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    def test_newest_version_first_whatever_its_hash(self):
        # "e092d55" sorts after "3a1b2c4" as text, but its run is older
        self.write("archive/e092d55/macos-arm64.json", report(date="2026-12-06T12:00:00Z"))
        self.write("archive/3a1b2c4/macos-arm64.json", report(date="2026-12-20T09:00:00Z"))
        self.write("archive/3a1b2c4/linux-x86_64.json", report("linux-x86_64", date="2026-12-19T09:00:00Z"))
        versions = [version for version, _ in build_site.archived_reports(self.dir / "archive")]
        self.assertEqual(versions, ["3a1b2c4", "3a1b2c4", "e092d55"])

    def test_pages_have_one_panel_per_report(self):
        reports = [
            ("v1", self.write("a.json", report())),
            ("v1", self.write("b.json", report(mgh=False))),  # same runner, no preset: another panel
        ]
        build_site.build(reports, self.dir / "site")
        index = (self.dir / "site" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-runner="macos-arm64 · MGH"', index)
        self.assertIn('data-runner="macos-arm64"', index)
        for asset in build_site.ASSETS:
            self.assertTrue((self.dir / "site" / asset).is_file(), asset)

    def test_two_reports_of_one_runner_and_preset_are_refused(self):
        reports = [("v1", self.write("a.json", report())), ("v1", self.write("b.json", report()))]
        with self.assertRaisesRegex(ValueError, "both macos-arm64 · MGH runs of version v1"):
            build_site.build(reports, self.dir / "site")
        # in two versions, they are two panels
        reports[1] = ("v2", reports[1][1])
        build_site.build(reports, self.dir / "site")

    def test_a_row_that_report_js_cannot_draw_is_refused(self):
        reports = [("v1", self.write("old.json", report(n_system=None)))]
        with self.assertRaisesRegex(ValueError, "missing n_system"):
            build_site.build(reports, self.dir / "site")

    def test_a_report_without_runner_is_refused(self):
        content = report()
        del content["run"]["runner"]
        with self.assertRaisesRegex(ValueError, "old.json"):
            build_site.build([("v1", self.write("old.json", content))], self.dir / "site")

    def test_bounded_variants_get_their_own_group(self):
        data = build_site.report_data(report(problem="mgh.pb3:bounded"))
        self.assertEqual(data["problems"], [{"label": "mgh.pb3:bounded", "group": "mgh:bounded", "nvar": 2}])


if __name__ == "__main__":
    unittest.main()
