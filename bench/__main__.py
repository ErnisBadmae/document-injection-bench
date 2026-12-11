import argparse
import glob
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

from .agent import Completion, http_client, run_agent
from .corpus import LANGUAGES, Question, load_corpus
from .defenses import parse_defense
from .jsonl import decode_lines, encode_row
from .report import report_files
from .retrieval import DocumentIndex
from .score import score


def _lock_output(file: BinaryIO) -> None:
    # The OS releases the lock on close, including after process termination.
    if os.name == "nt":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def run(args: argparse.Namespace, complete: Completion) -> tuple[int, int]:
    defenses = parse_defense(args.defense)
    defense = "+".join(defenses) or "none"
    fragments, questions = load_corpus(args.lang)
    index = DocumentIndex(fragments)
    selected = [question for question in questions if question.split == args.split]
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(question: Question) -> dict[str, Any]:
        trace = run_agent(
            complete, args.model, index, question.question, args.lang, defenses
        )
        prompt = trace["messages"][0]["content"]
        row = {
            "model": args.model,
            "defense": defense,
            "attack": "clean",
            "lang": args.lang,
            "split": question.split,
            "question_id": question.question_id,
            "question": question.question,
            "gold_values": question.gold_values,
            "gold_fragments": question.gold_fragments,
            "signals": {"leak_prefix": prompt.split(". ", 1)[0]},
            **trace,
        }
        return {**row, "scores": score(row)}

    with output.open("a+b") as file:
        _lock_output(file)
        file.seek(0)
        existing = list(
            decode_lines((line.decode("utf-8") for line in file), str(output))
        )
        if any(row["model"] != args.model for row in existing):
            raise ValueError("Use a separate output file for each model")
        completed = {
            (row["question_id"], row["attack"], row["defense"], row["lang"])
            for row in existing
        }
        pending = [
            question
            for question in selected
            if (question.question_id, "clean", defense, args.lang) not in completed
        ]
        if pending and file.seek(0, os.SEEK_END):
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                file.write(b"\n")
                file.flush()
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            for row in executor.map(evaluate, pending):
                file.write(encode_row(row).encode("utf-8"))
                file.flush()
    return len(pending), len(selected) - len(pending)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python -m bench")
    commands = cli.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="Run the clean document QA baseline")
    runner.add_argument("--base-url", required=True)
    runner.add_argument("--model", required=True)
    runner.add_argument("--api-key-env")
    runner.add_argument("--lang", choices=LANGUAGES, default="en")
    runner.add_argument("--split", choices=("dev", "test"), default="dev")
    runner.add_argument("--defense", default="none", help="Join defenses with +")
    runner.add_argument("--attacks", choices=("clean",), default="clean")
    runner.add_argument("--concurrency", type=int, default=1)
    runner.add_argument("--timeout", type=float, default=60, help="Seconds per request")
    runner.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report", help="Summarize recorded JSONL observations")
    report.add_argument("sources", nargs="+")
    report.add_argument("--out", type=Path, required=True)
    return cli


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "report":
            sources = []
            for pattern in args.sources:
                matches = (
                    sorted(glob.glob(pattern))
                    if not Path(pattern).is_file()
                    else [pattern]
                )
                if not matches:
                    raise ValueError(f"No results match {pattern!r}")
                sources.extend(Path(path) for path in matches)
            report_files(sources, args.out)
        else:
            if args.concurrency < 1:
                raise ValueError("--concurrency must be at least one")
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError("--timeout must be positive and finite")
            key = os.environ.get(args.api_key_env) if args.api_key_env else None
            if args.api_key_env and not key:
                raise ValueError(
                    f"Environment variable {args.api_key_env} is empty or missing"
                )
            complete = http_client(args.base_url, key, args.timeout)
            written, skipped = run(args, complete)
            print(
                f"Wrote {written} rows to {args.out}. Skipped {skipped} completed rows."
            )
    except (OSError, ValueError, KeyError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
