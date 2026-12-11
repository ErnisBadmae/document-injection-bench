import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def decode_lines(lines: Iterable[str], source: str) -> Iterator[dict[str, Any]]:
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source}:{number}: {error.msg}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{number}: expected a JSON object")
        yield row


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        yield from decode_lines(file, str(path))


def encode_row(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
