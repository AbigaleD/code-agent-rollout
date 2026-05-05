#!/usr/bin/env python3
"""Count message roles in mini-SWE-agent trajectory JSON files."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, TextIO


COUNTED_ROLES = ("system", "user", "assistant", "tool")
QUALITY_FIELDS = (
    "trajectory_length",
    "tool_call_count",
    "edit_action_count",
    "test_action_count",
    "error_observation_count",
    "max_context_chars",
    "total_content_chars",
    "assistant_to_tool_ratio",
    "repeated_action_count",
    "repeated_action_ratio",
    "final_patch_exists",
)
EDIT_ACTION_RE = re.compile(
    r"\b(apply_patch|git apply|patch|sed\s+-i|perl\s+-pi|write_text|cat\s+>|tee\s+|mv\s+|cp\s+|rm\s+|touch\s+)\b"
    r"|>\s*[\w./-]+",
    re.IGNORECASE,
)
TEST_ACTION_RE = re.compile(
    r"\b(pytest|unittest|tox|runtests|npm\s+test|yarn\s+test|pnpm\s+test|mvn\s+test|go\s+test|cargo\s+test)\b",
    re.IGNORECASE,
)
ERROR_OBSERVATION_RE = re.compile(r"\b(traceback|exception|error|failed|failure)\b", re.IGNORECASE)
RETURNCODE_RE = re.compile(r"<returncode>(-?\d+)</returncode>")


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


def quality_metrics(
    messages: Iterable[dict[str, Any]],
    data: dict[str, Any] | None = None,
    counts: Counter[str] | None = None,
) -> dict[str, Any]:
    """Compute rollout-quality metrics beyond raw message counts."""
    message_list = list(messages)
    counts = counts or count_messages(message_list)
    actions: list[str] = []
    error_observation_count = 0
    max_context_chars = 0
    total_content_chars = 0

    for message in message_list:
        text = message_text(message)
        total_content_chars += len(text)
        max_context_chars = max(max_context_chars, total_content_chars)
        actions.extend(assistant_actions(message))

        if infer_role(message) == "tool" and is_error_observation(tool_output(message)):
            error_observation_count += 1

    normalized_actions = [normalize_action(action) for action in actions if normalize_action(action)]
    repeated_action_count = len(normalized_actions) - len(set(normalized_actions))
    tool_count = counts["tool"]

    return {
        "trajectory_length": counts["total"],
        "tool_call_count": len(actions),
        "edit_action_count": sum(1 for action in actions if is_edit_action(action)),
        "test_action_count": sum(1 for action in actions if is_test_action(action)),
        "error_observation_count": error_observation_count,
        "max_context_chars": max_context_chars,
        "total_content_chars": total_content_chars,
        "assistant_to_tool_ratio": round(counts["assistant"] / tool_count, 4) if tool_count else 0.0,
        "repeated_action_count": repeated_action_count,
        "repeated_action_ratio": round(repeated_action_count / len(normalized_actions), 4) if normalized_actions else 0.0,
        "final_patch_exists": final_patch_exists(data, message_list),
    }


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


def message_text(message: dict[str, Any]) -> str:
    """Return a text proxy for context-size estimates and keyword metrics."""
    parts: list[str] = []
    for key in ("content", "output", "reasoning_content"):
        if key in message:
            parts.append(content_to_text(message[key]))

    if message.get("object") == "response":
        parts.extend(response_output_text(message.get("output")))

    if message.get("tool_calls"):
        parts.append(value_to_text(message["tool_calls"]))
    if message.get("function_call"):
        parts.append(value_to_text(message["function_call"]))

    return "\n".join(part for part in parts if part)


def response_output_text(output: Any) -> list[str]:
    if not isinstance(output, list):
        return [value_to_text(output)] if output is not None else []

    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            parts.append(value_to_text(item))
            continue
        if item.get("type") == "message":
            parts.append(content_to_text(item.get("content", "")))
        elif item.get("type") == "function_call":
            parts.append(value_to_text(item.get("arguments", "")))
        elif item.get("summary"):
            parts.append(value_to_text(item.get("summary")))
    return parts


def value_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def content_to_text(value: Any) -> str:
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(value_to_text(item["text"]))
                elif "content" in item:
                    parts.append(content_to_text(item["content"]))
                else:
                    parts.append(value_to_text(item))
            else:
                parts.append(value_to_text(item))
        return "\n".join(part for part in parts if part)

    if isinstance(value, dict):
        if "text" in value:
            return value_to_text(value["text"])
        if "content" in value:
            return content_to_text(value["content"])

    return value_to_text(value)


def assistant_actions(message: dict[str, Any]) -> list[str]:
    if infer_role(message) != "assistant":
        return []

    actions: list[str] = []
    for call in message.get("tool_calls") or []:
        command = command_from_tool_call(call)
        if command:
            actions.append(command)

    if message.get("function_call"):
        command = command_from_tool_call(message["function_call"])
        if command:
            actions.append(command)

    if message.get("object") == "response" and isinstance(message.get("output"), list):
        for item in message["output"]:
            if isinstance(item, dict) and item.get("type") == "function_call":
                command = command_from_arguments(item.get("arguments"))
                if command:
                    actions.append(command)

    return actions


def command_from_tool_call(call: Any) -> str:
    if not isinstance(call, dict):
        return ""
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    command = command_from_arguments(function.get("arguments"))
    if command:
        return command
    return value_to_text(call)


def command_from_arguments(arguments: Any) -> str:
    if isinstance(arguments, dict):
        value = arguments.get("command") or arguments.get("cmd")
        return value_to_text(value) if value else value_to_text(arguments)

    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
        return command_from_arguments(parsed)

    return value_to_text(arguments)


def tool_output(message: dict[str, Any]) -> str:
    if "content" in message:
        return value_to_text(message["content"])
    if "output" in message:
        return value_to_text(message["output"])
    return ""


def is_error_observation(output: str) -> bool:
    match = RETURNCODE_RE.search(output)
    if match and int(match.group(1)) != 0:
        return True
    return bool(ERROR_OBSERVATION_RE.search(output))


def is_edit_action(action: str) -> bool:
    return bool(EDIT_ACTION_RE.search(action))


def is_test_action(action: str) -> bool:
    return bool(TEST_ACTION_RE.search(action))


def normalize_action(action: str) -> str:
    return re.sub(r"\s+", " ", action.strip().lower())


def final_patch_exists(data: dict[str, Any] | None, messages: Iterable[dict[str, Any]]) -> bool:
    if isinstance(data, dict):
        submission = data.get("info", {}).get("submission") if isinstance(data.get("info"), dict) else None
        if contains_patch(value_to_text(submission)):
            return True

    for message in messages:
        if infer_role(message) == "exit" and contains_patch(message_text(message)):
            return True
    return False


def contains_patch(text: str) -> bool:
    return "diff --git " in text or ("\n--- a/" in text and "\n+++ b/" in text)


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


def process_source_result(source: str) -> dict[str, Any]:
    data = load_json(source)
    messages = extract_messages(data)
    counts = count_messages(messages)
    return make_result(source, counts, quality_metrics(messages, data if isinstance(data, dict) else None, counts))


def make_result(source: str, counts: Counter[str], quality: dict[str, Any] | None = None) -> dict[str, Any]:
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
        "quality": quality or {},
    }


def write_json(results: list[dict[str, Any]], stdout: TextIO) -> None:
    json.dump(results, stdout, indent=2)
    print(file=stdout)


def write_csv(results: list[dict[str, Any]], stdout: TextIO) -> None:
    fieldnames = ("source", "system", "user", "assistant", "tool", "other", "total", "other_roles", *QUALITY_FIELDS)
    writer = csv.DictWriter(stdout, fieldnames=fieldnames)
    writer.writeheader()
    for result in results:
        row = {"source": result["source"], **result["counts"]}
        row["other_roles"] = json.dumps(result["other_roles"], sort_keys=True)
        row.update(result["quality"])
        writer.writerow(row)


def sft_record(source: str, data: Any) -> dict[str, Any]:
    return {"source": source, "messages": normalize_sft_messages(extract_messages(data))}


def normalize_sft_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for message in messages:
        role = infer_role(message)
        if role not in COUNTED_ROLES:
            continue

        item: dict[str, Any] = {"role": role, "content": sft_content(message)}
        actions = assistant_actions(message)
        if role == "assistant" and actions:
            item["tool_calls"] = [{"name": "bash", "arguments": {"command": action}} for action in actions]
        normalized.append(item)
    return normalized


def sft_content(message: dict[str, Any]) -> str:
    if infer_role(message) == "tool":
        return tool_output(message)
    if message.get("object") == "response":
        message_parts = []
        for item in message.get("output") or []:
            if isinstance(item, dict) and item.get("type") == "message":
                message_parts.append(content_to_text(item.get("content", "")))
        return "\n".join(part for part in message_parts if part)
    return content_to_text(message.get("content", ""))


def write_sft_jsonl(records: list[dict[str, Any]], path: str) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")


def flatten_result(result: dict[str, Any]) -> dict[str, Any]:
    row = {"source": result["source"], **result["counts"], **result["quality"]}
    row["other_roles"] = json.dumps(result["other_roles"], sort_keys=True)
    return row


def write_jsonl(records: Iterable[dict[str, Any]], output: str, stdout: TextIO) -> None:
    if output == "-":
        for record in records:
            json.dump(record, stdout, ensure_ascii=False)
            print(file=stdout)
        return

    with Path(output).open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, ensure_ascii=False)
            handle.write("\n")


def write_filtered_csv(results: list[dict[str, Any]], output: str, stdout: TextIO) -> None:
    fieldnames = ("source", "system", "user", "assistant", "tool", "other", "total", "other_roles", *QUALITY_FIELDS)
    handle = stdout if output == "-" else Path(output).open("w", encoding="utf-8", newline="")
    try:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(flatten_result(result))
    finally:
        if output != "-":
            handle.close()


def result_passes_filters(result: dict[str, Any], args: argparse.Namespace) -> bool:
    quality = result["quality"]
    checks = (
        (args.max_errors is None or quality["error_observation_count"] <= args.max_errors),
        (args.min_edit_actions is None or quality["edit_action_count"] >= args.min_edit_actions),
        (args.min_test_actions is None or quality["test_action_count"] >= args.min_test_actions),
        (args.max_repeated_action_ratio is None or quality["repeated_action_ratio"] <= args.max_repeated_action_ratio),
        (args.max_context_chars is None or quality["max_context_chars"] <= args.max_context_chars),
        (args.max_trajectory_length is None or quality["trajectory_length"] <= args.max_trajectory_length),
        (args.min_tool_calls is None or quality["tool_call_count"] >= args.min_tool_calls),
        (args.max_tool_calls is None or quality["tool_call_count"] <= args.max_tool_calls),
        (not args.require_final_patch or quality["final_patch_exists"]),
    )
    return all(checks)


def build_filter_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trajectory_metrics.py filter",
        description="Filter trajectories by rollout-quality metrics for SFT/RL data preparation.",
    )
    parser.add_argument("trajectories", nargs="+", help="Path(s) to .traj.json files.", metavar="PATH")
    parser.add_argument("--format", choices=("jsonl", "csv"), default="jsonl", help="Filtered metrics output format.")
    parser.add_argument("--output", default="-", help="Path for filtered metrics. Defaults to stdout.")
    parser.add_argument("--sft-output", help="Optional JSONL path for normalized SFT records from selected trajectories.")
    parser.add_argument("--max-errors", type=int, help="Keep trajectories with at most N error observations.")
    parser.add_argument("--min-edit-actions", type=int, help="Keep trajectories with at least N edit-like actions.")
    parser.add_argument("--min-test-actions", type=int, help="Keep trajectories with at least N test-like actions.")
    parser.add_argument("--max-repeated-action-ratio", type=float, help="Keep trajectories with repetition ratio <= VALUE.")
    parser.add_argument("--max-context-chars", type=int, help="Keep trajectories whose context-size proxy is <= N chars.")
    parser.add_argument("--max-trajectory-length", type=int, help="Keep trajectories with at most N messages.")
    parser.add_argument("--min-tool-calls", type=int, help="Keep trajectories with at least N tool calls.")
    parser.add_argument("--max-tool-calls", type=int, help="Keep trajectories with at most N tool calls.")
    parser.add_argument("--require-final-patch", action="store_true", help="Keep only trajectories with a final patch.")
    return parser


def filter_main(argv: list[str], stdout: TextIO, stderr: TextIO) -> int:
    args = build_filter_parser().parse_args(argv)
    selected: list[dict[str, Any]] = []
    sft_records: list[dict[str, Any]] = []
    exit_code = 0

    for source in args.trajectories:
        try:
            data = load_json(source)
            messages = extract_messages(data)
            counts = count_messages(messages)
            result = make_result(source, counts, quality_metrics(messages, data if isinstance(data, dict) else None, counts))
            if result_passes_filters(result, args):
                selected.append(result)
                if args.sft_output:
                    sft_records.append(sft_record(source, data))
        except TrajectoryError as exc:
            print(f"error: {exc}", file=stderr)
            exit_code = 1

    if args.format == "jsonl":
        write_jsonl(selected, args.output, stdout)
    else:
        write_filtered_csv(selected, args.output, stdout)

    if args.sft_output:
        write_sft_jsonl(sft_records, args.sft_output)

    print(f"selected {len(selected)}/{len(args.trajectories)} trajectories", file=stderr)
    return exit_code


def parse_label_values(raw: str) -> set[str]:
    return {value.strip().lower() for value in raw.split(",") if value.strip()}


def row_label(row: dict[str, str], label_col: str, positive_values: set[str], negative_values: set[str]) -> str:
    value = row.get(label_col, "").strip().lower()
    if value in positive_values:
        return "positive"
    if value in negative_values:
        return "negative"
    return "unknown"


def numeric_value(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or 0)
    except ValueError:
        return 0.0


def choose_positive(rows: list[dict[str, str]]) -> dict[str, str]:
    return min(rows, key=lambda row: (numeric_value(row, "error_observation_count"), numeric_value(row, "tool_call_count"), numeric_value(row, "total")))


def choose_negative(rows: list[dict[str, str]]) -> dict[str, str]:
    return max(rows, key=lambda row: (numeric_value(row, "error_observation_count"), numeric_value(row, "tool_call_count"), numeric_value(row, "total")))


def pair_item(row: dict[str, str]) -> dict[str, Any]:
    metric_keys = ("total", "tool_call_count", "edit_action_count", "test_action_count", "error_observation_count", "repeated_action_ratio")
    return {
        "source": row.get("source") or row.get("source_url", ""),
        "model": row.get("model", ""),
        "folder": row.get("folder", ""),
        "resolved": row.get("resolved", ""),
        "metrics": {key: row.get(key, "") for key in metric_keys if key in row},
    }


def build_pair_manifest(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    positive_values = parse_label_values(args.positive_values)
    negative_values = parse_label_values(args.negative_values)
    grouped: dict[str, dict[str, list[dict[str, str]]]] = {}

    for row in rows:
        group = row.get(args.group_col, "")
        if not group:
            continue
        label = row_label(row, args.label_col, positive_values, negative_values)
        if label == "unknown":
            continue
        grouped.setdefault(group, {"positive": [], "negative": []})[label].append(row)

    pairs: list[dict[str, Any]] = []
    for group, group_rows in sorted(grouped.items()):
        if not group_rows["positive"] or not group_rows["negative"]:
            continue
        chosen = choose_positive(group_rows["positive"])
        rejected = choose_negative(group_rows["negative"])
        pairs.append(
            {
                args.group_col: group,
                "chosen": pair_item(chosen),
                "rejected": pair_item(rejected),
                "preference": "chosen_resolved_rejected_unresolved",
            }
        )
    return pairs


def build_pair_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trajectory_metrics.py pair-manifest",
        description="Build resolved-vs-unresolved preference manifests from trajectory_metrics.csv.",
    )
    parser.add_argument("metrics_csv", help="CSV with per-trajectory metrics and a resolved/label column.")
    parser.add_argument("--output", default="-", help="JSONL output path. Defaults to stdout.")
    parser.add_argument("--group-col", default="instance_id", help="Column used to group comparable trajectories.")
    parser.add_argument("--label-col", default="resolved", help="Column containing success/failure labels.")
    parser.add_argument("--positive-values", default="true,1,yes,resolved", help="Comma-separated positive labels.")
    parser.add_argument("--negative-values", default="false,0,no,unresolved", help="Comma-separated negative labels.")
    return parser


def pair_manifest_main(argv: list[str], stdout: TextIO, stderr: TextIO) -> int:
    args = build_pair_parser().parse_args(argv)
    try:
        with Path(args.metrics_csv).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        print(f"error: {args.metrics_csv}: cannot read file: {exc}", file=stderr)
        return 1

    pairs = build_pair_manifest(rows, args)
    write_jsonl(pairs, args.output, stdout)
    print(f"wrote {len(pairs)} preference pairs", file=stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute message-count metrics for mini-SWE-agent trajectory JSON files.",
        epilog="Additional subcommands: filter for quality-based trajectory selection; pair-manifest for resolved-vs-unresolved preference data.",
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
    parser.add_argument(
        "--sft-output",
        help="Write normalized system/user/assistant/tool messages as JSONL for SFT data construction.",
        metavar="PATH",
    )
    return parser


def metrics_main(argv: list[str], stdout: TextIO, stderr: TextIO) -> int:
    args = build_parser().parse_args(argv)
    exit_code = 0
    processed: list[tuple[str, Counter[str], dict[str, Any]]] = []
    sft_records: list[dict[str, Any]] = []

    for source in args.trajectories:
        try:
            data = load_json(source)
            messages = extract_messages(data)
            counts = count_messages(messages)
            processed.append((source, counts, quality_metrics(messages, data if isinstance(data, dict) else None, counts)))
            if args.sft_output:
                sft_records.append(sft_record(source, data))
        except TrajectoryError as exc:
            print(f"error: {exc}", file=stderr)
            exit_code = 1

    if args.sft_output and sft_records:
        write_sft_jsonl(sft_records, args.sft_output)

    results = [make_result(source, counts, quality) for source, counts, quality in processed]
    if args.format == "json":
        write_json(results, stdout)
    elif args.format == "csv":
        write_csv(results, stdout)
    else:
        multiple_sources = len(processed) > 1
        for index, (source, counts, _quality) in enumerate(processed):
            if index:
                print(file=stdout)
            if multiple_sources:
                print(f"== {source} ==", file=stdout)
            print(format_counts(counts, include_other=not args.hide_other), file=stdout)

    return exit_code


def main(argv: list[str] | None = None, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and argv[0] == "filter":
            return filter_main(argv[1:], stdout, stderr)
        if argv and argv[0] == "pair-manifest":
            return pair_manifest_main(argv[1:], stdout, stderr)
        return metrics_main(argv, stdout, stderr)
    except BrokenPipeError:
        try:
            stdout.close()
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
