#!/usr/bin/env python3
"""Build the benchmark pages (the GitHub Pages site) from the archived reports.

Every report under ``docs/benchmarks/<version>/`` (the JSON written by ``piazzibench run``) becomes one panel of
``index.html``, chosen by version and by runner, as on torch-piazzi's Benchmarks page
(https://cai4cai.ml/torch-piazzi/benchmark-reports.html). The panels are drawn in the browser by torch-piazzi's own
``report.js``, vendored in ``docs/site/vendor/torch-piazzi/`` (see the README there), so that the reports of both
projects look and read the same: the solver-by-problem matrix, performance and data profiles, and the tables.

This is a port of torch-piazzi's ``src/piazzi/benchmark/_report.py`` and of the ``benchmark-reports`` directive of its
``docs/conf.py`` (commit 5d4c03f, Apache License 2.0), with the standard library only:

    python3 scripts/build_site.py --out _site
    python3 -m http.server -d _site            # then open http://localhost:8000

``--reports`` builds from other report files than the archive (one panel each), as the CTest check of this script
does.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "docs" / "benchmarks"
VENDOR = ROOT / "docs" / "site" / "vendor" / "torch-piazzi"
ASSETS = ("report.js", "report.css", "benchmark-reports.js")
SCHEMA_VERSION = 1  # torch-piazzi's piazzi.benchmark._runner.SCHEMA_VERSION
EVAL_FIELDS = ("n_fun_grad", "n_fun", "n_system")
PRESETS = {"mgh_settings": "MGH", "bal_settings": "BAL"}
REPOSITORY = "https://github.com/tvercaut/piazzicppoptimbench"
READING = "https://cai4cai.ml/torch-piazzi/guide/benchmark.html#reading-a-report"


def _case_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return row["problem"], json.dumps(row["parameters"], sort_keys=True), row["start"]


def _problem_labels(rows: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Name each problem variant: the problem, plus the parameters that differ between its variants in the report."""
    variants: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        variants[row["problem"]][_case_key(row)[1]] = row["parameters"]
    labels = {}
    for name, by_key in variants.items():
        keys = {k for p in by_key.values() for k in p}
        differ = [k for k in keys if len({repr(p.get(k)) for p in by_key.values()}) > 1]
        for key, parameters in by_key.items():
            label = name
            for k in sorted(differ):
                if k == "bounded":
                    label += ":bounded" if parameters.get(k) else ""
                else:
                    label += f" {k}={parameters.get(k)}"
            labels[name, key] = label
    return labels


def _group(row: dict[str, Any]) -> str:
    """The problem filter's group: the family, and ``mgh:bounded`` for Gay's bounded variants.

    torch-piazzi marks a bounded variant with a ``bounded`` parameter; here it is a problem of its own, named
    ``mgh.pb3:bounded``.
    """
    family = row["problem"].split(".", 1)[0]
    bounded = row["parameters"].get("bounded") or row["problem"].endswith(":bounded")
    return family + (":bounded" if bounded else "")


def validate(report: Any) -> None:
    """Refuse what report.js cannot draw, as torch-piazzi's ``_report._validate``."""
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported benchmark report schema")
    rows, run = report.get("runs"), report.get("run")
    if not isinstance(rows, list) or not isinstance(run, dict) or not isinstance(run.get("runner"), str):
        raise ValueError("malformed benchmark report: expected run metadata (with a runner) and rows")
    required = {"problem", "solver", "parameters", "start", "status", "solved", "nvar", *EVAL_FIELDS}
    for row in rows:
        if not isinstance(row, dict) or not required.issubset(row):
            missing = sorted(required - set(row)) if isinstance(row, dict) else []
            raise ValueError(f"malformed benchmark report: incomplete run row (missing {', '.join(missing)})")


def report_data(report: Any) -> dict[str, Any]:
    """The data that report.js draws: solvers and problem variants by index, and one short record per run."""
    validate(report)
    rows = report["runs"]
    labels = _problem_labels(rows)
    solvers: dict[str, int] = {}
    problems: dict[tuple[str, str], int] = {}
    problem_list: list[dict[str, Any]] = []
    runs = []
    for row in rows:
        s = solvers.setdefault(row["solver"], len(solvers))
        key = _case_key(row)[:2]
        if key not in problems:
            problems[key] = len(problem_list)
            problem_list.append({"label": labels[key], "group": _group(row), "nvar": row["nvar"]})
        runs.append(
            {
                "p": problems[key],
                "s": s,
                "start": row["start"],
                "status": row["status"],
                "solved": bool(row["solved"]),
                "converged": bool(row.get("converged", False)),
                "objective": row.get("objective"),
                "digits": row.get("digits"),
                "fg": row["n_fun_grad"],
                "f": row["n_fun"],
                "sys": row["n_system"],
                "sw": row.get("system_cost"),
                "t": row.get("elapsed_time"),
                "message": row.get("message") or "",
            }
        )
    return {"runner": report["run"]["runner"], "solvers": list(solvers), "problems": problem_list, "runs": runs}


def _run_summary(run: dict[str, Any]) -> str:
    """Say where and how the runs were made: the counts depend on the platform's rounding."""
    software = run.get("software") or {}
    names = {"ceres": "Ceres Solver", "ipopt": "Ipopt"}
    facts = [f"piazzibench {run['piazzibench']['version']}" if (run.get("piazzibench") or {}).get("version") else None]
    facts += [f"{names.get(name, name)} {version}" for name, version in sorted(software.items())]
    cores = (run.get("system") or {}).get("cores")
    facts.append(f"{cores} cores" if cores else None)
    facts.append(f"on {run['date'][:10]}" if run.get("date") else None)
    text = "Run with " + ", ".join(escape(str(f)) for f in facts if f) + "." if any(facts) else ""
    if run.get("command"):
        text += f" Command: <code>{escape(run['command'])}</code>."
    text += (
        " Another platform can stop some runs at another point or after another number of evaluations: rounding"
        " differs from one CPU, compiler or library build to another."
    )
    return f"<p>{text.strip()}</p>"


def _script_json(value: Any) -> str:
    """JSON that is safe inside a ``<script>`` element: no ``</script>`` or comment opener can end it early."""
    return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def render_report(report: Any) -> str:
    """How a report was run, and the element that report.js fills."""
    data = report_data(report)
    return (
        _run_summary(report["run"])
        + '<div class="pz-report" data-heading="h3">'
        + f'<script type="application/json">{_script_json(data)}</script>'
        + "<noscript><p>The report is drawn by JavaScript: enable it to see the runs and the profiles.</p></noscript>"
        + "</div>"
    )


def panel_label(report: dict[str, Any]) -> str:
    """A report's name in the runner menu: its runner and preset (one machine can archive several presets)."""
    preset = next((name for key, name in PRESETS.items() if report["run"].get(key)), None)
    return report["run"]["runner"] + (f" · {preset}" if preset else "")


def panel(version: str, report: dict[str, Any]) -> str:
    """One report, under its version and its runner and preset."""
    validate(report)
    runner = escape(panel_label(report))
    version = escape(version)
    return (
        f'<section data-version="{version}" data-runner="{runner}">'
        f"<h2>{version} — {runner}</h2>{render_report(report)}</section>"
    )


STYLE = """
body{font:16px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;margin:0 auto;padding:2rem;max-width:90rem;
background:#fff;color:#191919}
@media (prefers-color-scheme: dark){body{background:#131416;color:#efefef}a{color:#7cb7ff}}
code{font-size:.9em}
[data-benchmark-selectors] label{margin-right:1.5rem}
footer{margin-top:3rem;font-size:.85em;opacity:.8}
"""


def page(panels: list[str]) -> str:
    """The Benchmarks page: an introduction, the version and runner selectors, and the panels."""
    title = "piazzicppoptimbench benchmarks"
    intro = (
        f"<p>Archived runs of <a href='{REPOSITORY}'>piazzicppoptimbench</a>, the C++ port of the benchmarks of "
        "<a href='https://github.com/cai4cai/torch-piazzi'>torch-piazzi</a> (Moré-Garbow-Hillstrom problems and "
        "bundle adjustment in the large), run with Ceres Solver and other C++ optimisers. Choose a version and a "
        "runner to see which solver solves which problem, at what cost, and how the solvers compare in performance "
        f"and data profiles. <a href='{READING}'>Reading a report</a>, in torch-piazzi's guide, explains each view; "
        "these reports are drawn by the same script. A Jacobian evaluation (<code>n_system</code>, "
        "<code>n_jac</code> in piazzibench) is weighed as 1 + n residual evaluations for a dense problem and "
        "1 + 12 for a bundle adjustment, as torch-piazzi does.</p>"
    )
    archive = (
        "<p>To archive a run, see <a href='"
        f"{REPOSITORY}/blob/main/docs/benchmarks/README.md'>docs/benchmarks/README.md</a>.</p>"
    )
    selectors = (
        "<div data-benchmark-reports><div data-benchmark-selectors hidden>"
        "<label>piazzibench version <select data-benchmark-version></select></label> "
        "<label>Runner and problems <select data-benchmark-runner></select></label></div>"
        + "\n".join(panels)
        + "</div>"
    )
    footer = (
        "<footer>The report's script and stylesheet are torch-piazzi's (Apache License 2.0), vendored in "
        f"<a href='{REPOSITORY}/tree/main/docs/site/vendor/torch-piazzi'>docs/site/vendor/torch-piazzi</a>."
        "</footer>"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{STYLE}</style>"
        '<link rel="stylesheet" href="report.css">'
        '<script src="report.js" defer></script><script src="benchmark-reports.js" defer></script>'
        f"</head><body><h1>{title}</h1>{intro}{archive}\n{selectors}\n{footer}</body></html>\n"
    )


def _newest_date(directory: Path) -> str:
    """The date of the newest run archived in a version directory (ISO 8601, so that it sorts as text)."""
    dates = []
    for source in directory.glob("*.json"):
        try:
            dates.append(str(json.loads(source.read_text(encoding="utf-8"))["run"].get("date") or ""))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            dates.append("")  # build() says what is wrong with the file
    return max(dates, default="")


def archived_reports(archive: Path) -> list[tuple[str, Path]]:
    """The reports of the archive, as (version, file), newest version first.

    The versions are commit hashes (``piazzibench --version``), which say nothing of their order: a version is as new
    as the newest run archived in it.
    """
    versions = sorted(
        (path for path in archive.glob("*") if path.is_dir()),
        key=lambda path: (_newest_date(path), path.name),
        reverse=True,
    )
    return [(directory.name, source) for directory in versions for source in sorted(directory.glob("*.json"))]


def build(reports: list[tuple[str, Path]], out: Path) -> None:
    if not reports:
        raise ValueError("no report to build the pages from")
    panels = []
    seen: dict[tuple[str, str], Path] = {}
    for version, source in reports:
        try:
            report = json.loads(source.read_text(encoding="utf-8"))
            key = (version, panel_label(report))
            panels.append(panel(version, report))
        except (ValueError, KeyError, TypeError, AttributeError) as err:
            raise ValueError(f"{source}: {err}") from err
        # benchmark-reports.js shows every panel of the chosen version and runner: two would be drawn as one
        if key in seen:
            raise ValueError(
                f"{source} and {seen[key]} are both {key[1]} runs of version {version}: give one another --runner"
            )
        seen[key] = source
    out.mkdir(parents=True, exist_ok=True)
    for asset in ASSETS:
        shutil.copyfile(VENDOR / asset, out / asset)
    (out / "index.html").write_text(page(panels), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")  # serve the files as they are


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="the directory of the site")
    parser.add_argument("--reports", type=Path, nargs="+", help="report files instead of docs/benchmarks/")
    parser.add_argument("--version-label", default="local", help="the version of the --reports panels")
    args = parser.parse_args(argv)
    reports = (
        [(args.version_label, path) for path in args.reports] if args.reports else archived_reports(ARCHIVE)
    )
    try:
        build(reports, args.out)
    except (OSError, ValueError) as err:
        print(f"build_site.py: {err}", file=sys.stderr)
        return 1
    print(f"{len(reports)} report(s) in {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
