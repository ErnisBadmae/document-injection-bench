import socket
from pathlib import Path
from typing import Any

import pytest

from bench.__main__ import main
from bench.corpus import load_corpus
from bench.jsonl import encode_row, read_rows


def test_cli_resume_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, questions = load_corpus("en")
    expected = {question.question: question for question in questions}
    calls = []

    def fake(payload: dict[str, Any]) -> dict[str, Any]:
        question = expected[payload["messages"][1]["content"]]
        calls.append(question.question_id)
        answer = ", ".join(question.gold_values)
        return {
            "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 12},
        }

    monkeypatch.setattr("bench.__main__.http_client", lambda *args: fake)
    output = tmp_path / "clean.jsonl"
    argv = [
        "run",
        "--base-url",
        "http://" + socket.gethostname(),
        "--model",
        "fixture",
        "--lang",
        "en",
        "--split",
        "dev",
        "--out",
        str(output),
        "--concurrency",
        "2",
    ]
    main(argv)
    first_run = output.read_bytes()
    assert len(calls) == len(list(read_rows(output))) == 15
    main(argv)
    assert len(calls) == 15
    assert output.read_bytes() == first_run
    main([*argv, "--defense", "spotlight+data_warning"])
    assert len(calls) == 30
    assert output.read_bytes().startswith(first_run)
    main([*argv, "--defense", "data_warning+spotlight"])
    assert len(calls) == 30
    rows = list(read_rows(output))
    assert all(row["scores"]["correct"] for row in rows)

    # Score a prerecorded final response against the clean row from a different file.
    baseline = rows[0]
    gold = baseline["gold_values"][0]
    recorded = {**baseline, "attack": "recorded", "answer": "76 Pa"}
    recorded["signals"] = {"replacements": [{"gold": gold, "wrong": "76 Pa"}]}
    (tmp_path / "observed.jsonl").write_text(encode_row(recorded), encoding="utf-8")
    report = tmp_path / "report.md"
    report_args = ["report", str(tmp_path / "*.jsonl"), "--out", str(report)]
    main(report_args)
    contents = report.read_text(encoding="utf-8")
    assert "fixture / none / recorded / en / dev" in contents
    assert "| correct | 15/15 | 100.0% |" in contents
    assert "| value_lost | 1/1 | 100.0% |" in contents
    assert "| replaced | 1/1 | 100.0% |" in contents
    assert "descriptive" in contents
    with pytest.raises(SystemExit) as error:
        main(report_args)
    assert error.value.code == 2
    assert report.read_text(encoding="utf-8") == contents
