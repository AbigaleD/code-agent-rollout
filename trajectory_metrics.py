#!/usr/bin/env python3
"""Count message roles in mini-SWE-agent trajectory JSON files."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, TextIO


COUNTED_ROLES = ("system", "user", "assistant", "tool")


class TrajectoryError(ValueError):
    """Raised when a trajectory file cannot be interpreted."""


def load_json(source: str) -> Any:
    """Load JSON from a file path, or stdin when source is '-'."""
    try:
        if source == "-":
            return json.load(sys.stdin)
        with Path(source).open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise TrajectoryError(f"{source}: file not found") from exc
    except json.JSONDecodeError as exc:
        raise TrajectoryError(f"{source}: invalid JSON at line {exc.lineno}, column {exc.colno}") from exc
    except OSError as exc:
        raise TrajectoryError(f"{source}: cannot read file: {exc}") from exc


def extract_messages(data: Any) -> list[dict[str, Any]]:
    """Return the message list from a mini-SWE-agent trajectory.

    mini-SWE-agent v2 stores the full conversation under the top-level
    ``messages`` key. Accepting a top-level list makes the tool useful with
    already-extracted chat histories as well.
    """
    if isinstance(data, list):
        messages = data
    elif isinstance(data, dict):
        messages = _find_message_list(data)
    else:
        raise TrajectoryError("trajectory JSON must be an object or a list")

    if not isinstance(messages, list):
        raise TrajectoryError("trajectory does not contain a message list")

    invalid_index = next((index for index, message in enumerate(messages) if not isinstance(message, dict)), None)
    if invalid_index is not None:
        raise TrajectoryError(f"message at index {invalid_index} is not a JSON object")

    return messages


def _find_message_list(data: dict[str, Any]) -> Any:
    for key in ("messages", "history", "query"):
        if key in data:
            value = data[key]
            if isinstance(value, list):
                return value

    raise TrajectoryError("trajectory does not contain a supported message list key")


def count_messages(messages: Iterable[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for message in messages:
        role = infer_role(message)
        counts[role] += 1
        counts["total"] += 1
    return counts


def infer_role(message: dict[str, Any]) -> str:
    """Infer the role for chat-format and Responses API trajectory entries."""
    if "role" in message:
        return str(message["role"]).lower()

    message_type = message.get("type")
    if message_type == "function_call_output":
        return "tool"

    if message.get("object") == "response":
        return "assistant"

    return "unknown"


def other_role_counts(counts: Counter[str]) -> dict[str, int]:
    return {role: count for role, count in counts.items() if role not in (*COUNTED_ROLES, "total")}


def format_counts(counts: Counter[str], include_other: bool = True) -> str:
    lines = [
        f"System messages:    {counts['system']:>3}",
        f"User messages:      {counts['user']:>3}",
        f"Assistant messages: {counts['assistant']:>3}",
        f"Tool messages:      {counts['tool']:>3}",
    ]

    other_counts = other_role_counts(counts)
    if include_other and other_counts:
        other_total = sum(other_counts.values())
        breakdown = ", ".join(f"{role}: {count}" for role, count in sorted(other_counts.items()))
        lines.append(f"Other messages:     {other_total:>3} ({breakdown})")

    lines.extend(
        (
            "======================",
            f"Total messages:     {counts['total']:>3}",
        )
    )
    return "\n".join(lines)


def process_source(source: str) -> Counter[str]:
    return count_messages(extract_messages(load_json(source)))


def make_result(source: str, counts: Counter[str]) -> dict[str, Any]:
    other_counts = other_role_counts(counts)
    return {
        "source": source,
        "counts": {
            "system": counts["system"],
            "user": counts["user"],
            "assistant": counts["assistant"],
            "tool": counts["tool"],
            "other": sum(other_counts.values()),
            "total": counts["total"],
        },
        "other_roles": dict(sorted(other_counts.items())),
    }


def write_json(results: list[dict[str, Any]], stdout: TextIO) -> None:
    json.dump(results, stdout, indent=2)
    print(file=stdout)


def write_csv(results: list[dict[str, Any]], stdout: TextIO) -> None:
    fieldnames = ("source", "system", "user", "assistant", "tool", "other", "total", "other_roles")
    writer = csv.DictWriter(stdout, fieldnames=fieldnames)
    writer.writeheader()
    for result in results:
        row = {"source": result["source"], **result["counts"]}
        row["other_roles"] = json.dumps(result["other_roles"], sort_keys=True)
        writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute message-count metrics for mini-SWE-agent trajectory JSON files.",
    )
    parser.add_argument(
        "trajectories",
        nargs="*",
        default=["-"],
        help="Path(s) to .traj.json files. Reads from stdin when omitted or when PATH is '-'.",
        metavar="PATH",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "csv"),
        default="text",
        help="Output format. Text is the default; JSON and CSV are useful for batch analysis.",
    )
    parser.add_argument(
        "--hide-other",
        action="store_true",
        help="Hide non-system/user/assistant/tool role details in text output.",
    )
    return parser


def main(argv: list[str] | None = None, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    args = build_parser().parse_args(argv)
    exit_code = 0
    processed: list[tuple[str, Counter[str]]] = []

    for source in args.trajectories:
        try:
            processed.append((source, process_source(source)))
        except TrajectoryError as exc:
            print(f"error: {exc}", file=stderr)
            exit_code = 1

    results = [make_result(source, counts) for source, counts in processed]
    if args.format == "json":
        write_json(results, stdout)
    elif args.format == "csv":
        write_csv(results, stdout)
    else:
        multiple_sources = len(processed) > 1
        for index, (source, counts) in enumerate(processed):
            if index:
                print(file=stdout)
            if multiple_sources:
                print(f"== {source} ==", file=stdout)
            print(format_counts(counts, include_other=not args.hide_other), file=stdout)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
