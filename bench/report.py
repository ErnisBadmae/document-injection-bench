from collections import defaultdict
from collections.abc import Iterable
from html import escape
from pathlib import Path
from typing import Any

from .jsonl import read_rows
from .score import METRICS, score, wilson


def baseline_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        row["model"],
        row["defense"],
        row["lang"],
        row["split"],
        row["question_id"],
    )


def markdown_cell(value: str) -> str:
    return escape(" ".join(value.split())).replace("|", "&#124;")


def render_report(rows: Iterable[dict[str, Any]]) -> str:
    unique = {}
    errors = 0
    for row in rows:
        if "error" in row:
            errors += 1
            continue
        identity = (*baseline_key(row), row["attack"])
        if identity in unique and unique[identity] != row:
            raise ValueError(f"Conflicting rows for {identity}")
        unique[identity] = row
    clean = {
        baseline_key(row): row["answer"]
        for row in unique.values()
        if row["attack"] == "clean"
    }
    groups = defaultdict(list)
    for row in unique.values():
        group = tuple(
            row[key] for key in ("model", "defense", "attack", "lang", "split")
        )
        groups[group].append(score(row, clean.get(baseline_key(row))))
    lines = [
        "# Document benchmark report",
        "",
        "Rates are descriptive with 95% Wilson intervals. Attacks on the same question "
        "are dependent. The value-lost denominator excludes rows without a matching "
        "clean answer.",
        "",
        f"Rows with a server error (excluded, counted as model failures): {errors}.",
        "",
    ]
    for group, outcomes in sorted(groups.items()):
        attributes = " / ".join(markdown_cell(value) for value in group)
        lines += [
            f"## {attributes}",
            "",
            "| Metric | Count | Rate | 95% Wilson interval |",
            "|---|---:|---:|---:|",
        ]
        for metric in METRICS:
            flags = [outcome[metric] for outcome in outcomes]
            known = [flag for flag in flags if flag is not None]
            count, total = sum(known), len(known)
            if total:
                lower, upper = wilson(count, total)
                lines.append(
                    f"| {metric} | {count}/{total} | {count / total:.1%} | "
                    f"{lower:.1%} to {upper:.1%} |"
                )
            else:
                lines.append(f"| {metric} | 0/0 | — | — |")
        lines.append("")
    if not groups:
        lines.extend(["No observations.", ""])
    return "\n".join(lines)


def report_files(sources: list[Path], destination: Path) -> None:
    report = render_report(row for source in sources for row in read_rows(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as file:
        file.write(report)
