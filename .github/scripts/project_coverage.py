"""Project coverage as Codecov counts it, from the coverage data of every CI test job.

A line is a hit when it ran and took every branch it has, a partial when it ran
but missed a branch, and a miss when it never ran. Coverage is hits over all
lines, rounded down to two decimals, as in Codecov's statuses and the README badge.

    python .github/scripts/project_coverage.py COVERAGE_JSON [--base SUMMARY --base-sha SHA]

COVERAGE_JSON is the `coverage json` report of the combined data. This commit's
numbers are written to coverage-summary.json for later runs to compare to, and
the description of the status is printed, with the change against a base summary
when there is one. Under GitHub Actions the description is also the step's
`description` output, and a table of the numbers goes to the job summary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

COUNTS = ("lines", "hits", "partials", "misses")


def summarise(report: dict) -> dict[str, int]:
    """Lines, hits, partials and misses from the totals of a `coverage json` report."""
    totals = report["totals"]
    partials = totals["num_partial_branches"]
    return {
        "lines": totals["num_statements"],
        "hits": totals["covered_lines"] - partials,
        "partials": partials,
        "misses": totals["missing_lines"],
    }


def hundredths(summary: dict[str, int]) -> int:
    """Coverage in hundredths of a percent, rounded down."""
    return 10000 * summary["hits"] // summary["lines"]


def percent(value: int, signed: bool = False) -> str:
    return f"{value / 100:{'+' if signed else ''}.2f}%"


def describe(head: dict[str, int], base: dict[str, int] | None, base_sha: str) -> str:
    """The status description, worded like Codecov's."""
    coverage = percent(hundredths(head))
    if base is not None:
        change = percent(hundredths(head) - hundredths(base), signed=True)
        return f"{coverage} ({change}) compared to {base_sha[:7]}"
    if base_sha:
        return f"{coverage}, no report of main at {base_sha[:7]} to compare to"
    return coverage


def table(head: dict[str, int], base: dict[str, int] | None, base_sha: str, jobs: int) -> str:
    """The numbers as Markdown, beside main's when there is a base summary."""
    names = ["Coverage"] + [name.capitalize() for name in COUNTS]

    def column(summary: dict[str, int]) -> list[str]:
        return [percent(hundredths(summary))] + [str(summary[name]) for name in COUNTS]

    if base is None:
        lines = ["| | This commit |", "|:--|--:|"]
        lines += [f"| {name} | {now} |" for name, now in zip(names, column(head))]
    else:
        changes = [percent(hundredths(head) - hundredths(base), signed=True)]
        changes += [f"{head[name] - base[name]:+d}" for name in COUNTS]
        lines = [f"| | main at {base_sha[:7]} | This commit | Change |", "|:--|--:|--:|--:|"]
        lines += [f"| {name} | {then} | {now} | {change} |"
                  for name, then, now, change in zip(names, column(base), column(head), changes)]
    return "\n".join([
        "### Project coverage", "", *lines, "",
        f"From the coverage data of {jobs} test jobs. A hit ran and took every branch, a "
        "partial ran but missed a branch, and a miss never ran; coverage is hits over "
        "lines, rounded down, as Codecov counts it.", "",
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="`coverage json` report of the combined data")
    parser.add_argument("--base", type=Path, help="summary of main to compare to, if it exists")
    parser.add_argument("--base-sha", default="", help="commit of main that summary is for")
    parser.add_argument("--jobs", type=int, default=1, help="number of test jobs combined")
    parser.add_argument("--summary", type=Path, default=Path("coverage-summary.json"),
                        help="where this commit's numbers are written")
    args = parser.parse_args(argv)

    head = summarise(json.loads(args.report.read_text()))
    base = json.loads(args.base.read_text()) if args.base and args.base.is_file() else None
    args.summary.write_text(json.dumps(head, indent=2) + "\n")

    description = describe(head, base, args.base_sha)
    print(description)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a") as f:
            f.write(f"description={description}\n")
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as f:
            f.write(table(head, base, args.base_sha, args.jobs))


if __name__ == "__main__":
    main()
