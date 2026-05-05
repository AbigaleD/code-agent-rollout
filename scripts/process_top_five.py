#!/usr/bin/env python3
"""Process all trajectories for the top five mini-SWE-agent v2 models."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trajectory_metrics import (  # noqa: E402
    QUALITY_FIELDS,
    count_messages,
    extract_messages,
    other_role_counts,
    quality_metrics,
)


BUCKET = "swe-bench-submissions"
S3_BASE_URL = f"https://{BUCKET}.s3.amazonaws.com"
LEADERBOARD_URL = "https://www.swebench.com/index.html"

TOP_FIVE_MODELS = (
    {
        "model": "Claude 4.5 Opus (high reasoning)",
        "folder": "20260217_mini-v2.0.0_claude-4-5-opus-high",
    },
    {
        "model": "Gemini 3 Flash (high reasoning)",
        "folder": "20260217_mini-v2.0.0_gemini-3-flash-high",
    },
    {
        "model": "MiniMax M2.5 (high reasoning)",
        "folder": "20260217_mini-v2.0.0_minimax-2-5-high",
    },
    {
        "model": "Claude Opus 4.6",
        "folder": "20260217_mini-v2.0.0_claude-4-6-opus",
    },
    {
        "model": "GPT-5-2 Codex",
        "folder": "20260219_mini-v2.0.0_gpt-5-2-codex",
    },
)


def read_url(url: str, timeout: int = 300, attempts: int = 5) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except TimeoutError as exc:
            last_error = exc
        except OSError as exc:
            last_error = exc

        if attempt < attempts:
            sleep_seconds = min(2**attempt, 30)
            print(f"Retrying {url} after {last_error!r} ({attempt}/{attempts})", file=sys.stderr)
            time.sleep(sleep_seconds)

    raise RuntimeError(f"Failed to read {url} after {attempts} attempts") from last_error


def fetch_json(url: str) -> Any:
    return json.loads(read_url(url).decode("utf-8"))


def list_s3_keys(prefix: str) -> list[str]:
    keys: list[str] = []
    continuation_token: str | None = None

    while True:
        params = {"list-type": "2", "prefix": prefix}
        if continuation_token:
            params["continuation-token"] = continuation_token
        url = f"{S3_BASE_URL}/?{urllib.parse.urlencode(params)}"

        xml_body = read_url(url)

        root = ET.fromstring(xml_body)
        namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        keys.extend(
            key.text or ""
            for key in root.findall("s3:Contents/s3:Key", namespace)
            if (key.text or "").endswith(".traj.json")
        )

        is_truncated = root.findtext("s3:IsTruncated", default="false", namespaces=namespace)
        if is_truncated != "true":
            break
        continuation_token = root.findtext("s3:NextContinuationToken", namespaces=namespace)
        if not continuation_token:
            raise RuntimeError(f"S3 listing for {prefix} was truncated without a continuation token")

    return keys


def instance_id_from_key(key: str) -> str:
    filename = key.rsplit("/", 1)[-1]
    return filename.removesuffix(".traj.json")


def leaderboard_entries() -> dict[str, dict[str, Any]]:
    html = read_url(LEADERBOARD_URL).decode("utf-8")
    marker = '<script type="application/json" id="leaderboard-data">'
    start = html.index(marker) + len(marker)
    end = html.index("</script>", start)
    data = json.loads(html[start:end].strip())
    bash_only = next(board for board in data if board["name"] == "bash-only")
    return {entry["folder"]: entry for entry in bash_only["results"]}


def analyze_trajectory(key: str) -> tuple[Counter[str], dict[str, Any]]:
    data = fetch_json(f"{S3_BASE_URL}/{key}")
    messages = extract_messages(data)
    counts = count_messages(messages)
    return counts, quality_metrics(messages, data if isinstance(data, dict) else None, counts)


def write_trajectory_metrics(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = (
        "model",
        "folder",
        "instance_id",
        "resolved",
        "system",
        "user",
        "assistant",
        "tool",
        "other",
        "total",
        "other_roles",
        *QUALITY_FIELDS,
        "source_url",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[int], percent: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * percent
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = index - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def mean_for(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [int(row[key]) for row in rows]
    return statistics.mean(values) if values else 0.0


def mean_float_for(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return statistics.mean(values) if values else 0.0


def summarize(rows: list[dict[str, Any]], leaderboard_by_folder: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows_by_folder: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_folder[row["folder"]].append(row)

    summary_rows: list[dict[str, Any]] = []
    for config in TOP_FIVE_MODELS:
        folder = config["folder"]
        model_rows = rows_by_folder[folder]
        totals = [int(row["total"]) for row in model_rows]
        resolved_rows = [row for row in model_rows if row["resolved"] == "true"]
        unresolved_rows = [row for row in model_rows if row["resolved"] == "false"]
        leaderboard_entry = leaderboard_by_folder.get(folder, {})

        summary_rows.append(
            {
                "model": config["model"],
                "folder": folder,
                "trajectories": len(model_rows),
                "leaderboard_resolved_percent": leaderboard_entry.get("resolved", ""),
                "mean_total": round(statistics.mean(totals), 2),
                "median_total": round(statistics.median(totals), 2),
                "p90_total": round(percentile(totals, 0.9), 2),
                "max_total": max(totals),
                "mean_assistant": round(mean_for(model_rows, "assistant"), 2),
                "mean_tool": round(mean_for(model_rows, "tool"), 2),
                "mean_total_resolved": round(mean_for(resolved_rows, "total"), 2),
                "mean_total_unresolved": round(mean_for(unresolved_rows, "total"), 2),
                "mean_tool_call_count": round(mean_for(model_rows, "tool_call_count"), 2),
                "mean_edit_action_count": round(mean_for(model_rows, "edit_action_count"), 2),
                "mean_test_action_count": round(mean_for(model_rows, "test_action_count"), 2),
                "mean_error_observation_count": round(mean_for(model_rows, "error_observation_count"), 2),
                "mean_repeated_action_ratio": round(mean_float_for(model_rows, "repeated_action_ratio"), 4),
                "final_patch_rate": round(mean_float_for(model_rows, "final_patch_exists"), 4),
                "mean_tool_calls_resolved": round(mean_for(resolved_rows, "tool_call_count"), 2),
                "mean_tool_calls_unresolved": round(mean_for(unresolved_rows, "tool_call_count"), 2),
                "mean_tests_resolved": round(mean_for(resolved_rows, "test_action_count"), 2),
                "mean_tests_unresolved": round(mean_for(unresolved_rows, "test_action_count"), 2),
                "mean_errors_resolved": round(mean_for(resolved_rows, "error_observation_count"), 2),
                "mean_errors_unresolved": round(mean_for(unresolved_rows, "error_observation_count"), 2),
            }
        )

    return summary_rows


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = (
        "model",
        "folder",
        "trajectories",
        "leaderboard_resolved_percent",
        "mean_total",
        "median_total",
        "p90_total",
        "max_total",
        "mean_assistant",
        "mean_tool",
        "mean_total_resolved",
        "mean_total_unresolved",
        "mean_tool_call_count",
        "mean_edit_action_count",
        "mean_test_action_count",
        "mean_error_observation_count",
        "mean_repeated_action_ratio",
        "final_patch_rate",
        "mean_tool_calls_resolved",
        "mean_tool_calls_unresolved",
        "mean_tests_resolved",
        "mean_tests_unresolved",
        "mean_errors_resolved",
        "mean_errors_unresolved",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_all(limit: int | None = None, workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    leaderboard_by_folder = leaderboard_entries()
    rows: list[dict[str, Any]] = []

    for config in TOP_FIVE_MODELS:
        folder = config["folder"]
        entry = leaderboard_by_folder.get(folder)
        if not entry:
            raise RuntimeError(f"Could not find leaderboard entry for {folder}")

        prefix = f"bash-only/{folder}/trajs/"
        keys = list_s3_keys(prefix)
        if limit is not None:
            keys = keys[:limit]
        per_instance_details = entry.get("per_instance_details") or {}
        print(f"Processing {config['model']}: {len(keys)} trajectories", file=sys.stderr)

        def process_key(key: str) -> dict[str, Any]:
            instance_id = instance_id_from_key(key)
            counts, quality = analyze_trajectory(key)
            extras = other_role_counts(counts)
            instance_details = per_instance_details.get(instance_id, {})
            row = {
                "model": config["model"],
                "folder": folder,
                "instance_id": instance_id,
                "resolved": str(instance_details.get("resolved", "")).lower(),
                "system": counts["system"],
                "user": counts["user"],
                "assistant": counts["assistant"],
                "tool": counts["tool"],
                "other": sum(extras.values()),
                "total": counts["total"],
                "other_roles": json.dumps(dict(sorted(extras.items())), sort_keys=True),
                "source_url": f"{S3_BASE_URL}/{key}",
            }
            row.update(quality)
            return row

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, row in enumerate(executor.map(process_key, keys), start=1):
                rows.append(row)
                if index % 100 == 0:
                    print(f"  {index}/{len(keys)}", file=sys.stderr)

    return rows, summarize(rows, leaderboard_by_folder)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process the Task #2 top-five mini-SWE-agent v2 trajectories.")
    parser.add_argument("--out-dir", default="data/task2", help="Directory for generated CSV files.")
    parser.add_argument("--limit", type=int, help="Process only the first N trajectories per model.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent trajectory downloads per model.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trajectory_rows, summary_rows = process_all(limit=args.limit, workers=args.workers)
    write_trajectory_metrics(trajectory_rows, out_dir / "trajectory_metrics.csv")
    write_summary(summary_rows, out_dir / "model_summary.csv")

    print(f"Wrote {len(trajectory_rows)} trajectory rows to {out_dir / 'trajectory_metrics.csv'}")
    print(f"Wrote {len(summary_rows)} summary rows to {out_dir / 'model_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
