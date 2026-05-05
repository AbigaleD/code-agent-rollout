from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import trajectory_metrics


class TrajectoryMetricsTest(unittest.TestCase):
    def test_counts_messages_from_mini_swe_agent_trajectory(self) -> None:
        trajectory = {
            "info": {},
            "messages": [
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "I'll inspect the repository."},
                {"role": "tool", "content": "file list"},
                {"role": "assistant", "content": "Done."},
            ],
            "trajectory_format": "mini-swe-agent-1.1",
        }

        counts = trajectory_metrics.count_messages(trajectory_metrics.extract_messages(trajectory))

        self.assertEqual(counts["system"], 1)
        self.assertEqual(counts["user"], 1)
        self.assertEqual(counts["assistant"], 2)
        self.assertEqual(counts["tool"], 1)
        self.assertEqual(counts["total"], 5)

    def test_accepts_top_level_message_list(self) -> None:
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "task"},
        ]

        counts = trajectory_metrics.count_messages(trajectory_metrics.extract_messages(messages))

        self.assertEqual(counts["system"], 1)
        self.assertEqual(counts["user"], 1)
        self.assertEqual(counts["total"], 2)

    def test_infers_roles_from_responses_api_messages(self) -> None:
        messages = [
            {"object": "response", "output": []},
            {"type": "function_call_output", "output": "<returncode>0</returncode>"},
            {"content": "missing role"},
        ]

        counts = trajectory_metrics.count_messages(trajectory_metrics.extract_messages(messages))

        self.assertEqual(counts["assistant"], 1)
        self.assertEqual(counts["tool"], 1)
        self.assertEqual(counts["unknown"], 1)
        self.assertEqual(counts["total"], 3)

    def test_cli_outputs_requested_metric_format(self) -> None:
        with TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "sample.traj.json"
            trajectory_path.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "instructions"},
                            {"role": "user", "content": "task"},
                            {"role": "assistant", "content": "answer"},
                            {"role": "tool", "content": "observation"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, "trajectory_metrics.py", str(trajectory_path)],
                check=True,
                capture_output=True,
                text=True,
            )

        self.assertIn("System messages:      1", result.stdout)
        self.assertIn("User messages:        1", result.stdout)
        self.assertIn("Assistant messages:   1", result.stdout)
        self.assertIn("Tool messages:        1", result.stdout)
        self.assertIn("Total messages:       4", result.stdout)

    def test_cli_can_hide_other_roles_in_text_output(self) -> None:
        with TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "sample.traj.json"
            trajectory_path.write_text(
                json.dumps({"messages": [{"role": "system"}, {"role": "exit"}]}),
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, "trajectory_metrics.py", "--hide-other", str(trajectory_path)],
                check=True,
                capture_output=True,
                text=True,
            )

        self.assertNotIn("Other messages", result.stdout)
        self.assertIn("Total messages:       2", result.stdout)

    def test_cli_json_output_is_machine_readable(self) -> None:
        with TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "sample.traj.json"
            trajectory_path.write_text(
                json.dumps({"messages": [{"role": "system"}, {"role": "exit"}]}),
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, "trajectory_metrics.py", "--format", "json", str(trajectory_path)],
                check=True,
                capture_output=True,
                text=True,
            )

        payload = json.loads(result.stdout)
        self.assertEqual(payload[0]["counts"]["system"], 1)
        self.assertEqual(payload[0]["counts"]["other"], 1)
        self.assertEqual(payload[0]["counts"]["total"], 2)
        self.assertEqual(payload[0]["other_roles"], {"exit": 1})

    def test_cli_csv_output_is_machine_readable(self) -> None:
        with TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "sample.traj.json"
            trajectory_path.write_text(
                json.dumps({"messages": [{"role": "assistant"}, {"type": "function_call_output"}]}),
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, "trajectory_metrics.py", "--format", "csv", str(trajectory_path)],
                check=True,
                capture_output=True,
                text=True,
            )

        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        self.assertEqual(rows[0]["assistant"], "1")
        self.assertEqual(rows[0]["tool"], "1")
        self.assertEqual(rows[0]["total"], "2")
        self.assertIn("tool_call_count", rows[0])

    def test_quality_metrics_capture_rollout_diagnostics(self) -> None:
        trajectory = {
            "info": {"submission": "diff --git a/pkg.py b/pkg.py\n--- a/pkg.py\n+++ b/pkg.py\n"},
            "messages": [
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "task"},
                {
                    "role": "assistant",
                    "content": "edit",
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": json.dumps({"command": "sed -i 's/a/b/' pkg.py"})}}
                    ],
                },
                {"role": "tool", "content": "<returncode>0</returncode>\n<output>ok</output>"},
                {
                    "role": "assistant",
                    "content": "test",
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": json.dumps({"command": "python -m unittest"})}}
                    ],
                },
                {"role": "tool", "content": "<returncode>1</returncode>\n<output>FAILED</output>"},
                {
                    "role": "assistant",
                    "content": "rerun",
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": json.dumps({"command": "python -m unittest"})}}
                    ],
                },
            ],
        }

        messages = trajectory_metrics.extract_messages(trajectory)
        counts = trajectory_metrics.count_messages(messages)
        quality = trajectory_metrics.quality_metrics(messages, trajectory, counts)

        self.assertEqual(quality["trajectory_length"], 7)
        self.assertEqual(quality["tool_call_count"], 3)
        self.assertEqual(quality["edit_action_count"], 1)
        self.assertEqual(quality["test_action_count"], 2)
        self.assertEqual(quality["error_observation_count"], 1)
        self.assertEqual(quality["assistant_to_tool_ratio"], 1.5)
        self.assertEqual(quality["repeated_action_count"], 1)
        self.assertEqual(quality["repeated_action_ratio"], 0.3333)
        self.assertTrue(quality["final_patch_exists"])

    def test_quality_metrics_extract_responses_api_actions(self) -> None:
        messages = [
            {
                "object": "response",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "I'll run tests."}]},
                    {"type": "function_call", "arguments": json.dumps({"command": "pytest tests/test_sample.py"})},
                ],
            },
            {"type": "function_call_output", "output": "<returncode>0</returncode>\n<output>passed</output>"},
        ]

        quality = trajectory_metrics.quality_metrics(messages)

        self.assertEqual(quality["tool_call_count"], 1)
        self.assertEqual(quality["test_action_count"], 1)
        self.assertEqual(quality["error_observation_count"], 0)

    def test_cli_can_export_sft_jsonl(self) -> None:
        with TemporaryDirectory() as temp_dir:
            trajectory_path = Path(temp_dir) / "sample.traj.json"
            sft_path = Path(temp_dir) / "sft.jsonl"
            trajectory_path.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "instructions"},
                            {"role": "user", "content": "task"},
                            {
                                "role": "assistant",
                                "content": "inspect",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "bash",
                                            "arguments": json.dumps({"command": "ls -la"}),
                                        }
                                    }
                                ],
                            },
                            {"role": "tool", "content": "<returncode>0</returncode>\n<output>files</output>"},
                            {"role": "exit", "content": "diff --git a/pkg.py b/pkg.py"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            subprocess.run(
                [
                    sys.executable,
                    "trajectory_metrics.py",
                    "--format",
                    "json",
                    "--sft-output",
                    str(sft_path),
                    str(trajectory_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(rows[0]["source"], str(trajectory_path))
        self.assertEqual([message["role"] for message in rows[0]["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(rows[0]["messages"][2]["tool_calls"][0]["arguments"]["command"], "ls -la")

    def test_filter_subcommand_selects_high_quality_trajectories(self) -> None:
        with TemporaryDirectory() as temp_dir:
            good_path = Path(temp_dir) / "good.traj.json"
            bad_path = Path(temp_dir) / "bad.traj.json"
            sft_path = Path(temp_dir) / "filtered_sft.jsonl"

            good_path.write_text(
                json.dumps(
                    {
                        "info": {"submission": "diff --git a/pkg.py b/pkg.py\n--- a/pkg.py\n+++ b/pkg.py\n"},
                        "messages": [
                            {"role": "system", "content": "instructions"},
                            {"role": "user", "content": "task"},
                            {
                                "role": "assistant",
                                "content": "edit",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "bash",
                                            "arguments": json.dumps({"command": "apply_patch <<'PATCH'\nPATCH"}),
                                        }
                                    }
                                ],
                            },
                            {"role": "tool", "content": "<returncode>0</returncode>\n<output>ok</output>"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bad_path.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "instructions"},
                            {"role": "user", "content": "task"},
                            {"role": "assistant", "content": "no edit"},
                            {"role": "tool", "content": "<returncode>1</returncode>\n<output>Traceback</output>"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    "trajectory_metrics.py",
                    "filter",
                    "--require-final-patch",
                    "--min-edit-actions",
                    "1",
                    "--max-errors",
                    "0",
                    "--sft-output",
                    str(sft_path),
                    str(good_path),
                    str(bad_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            rows = [json.loads(line) for line in result.stdout.splitlines()]
            sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], str(good_path))
        self.assertEqual(rows[0]["quality"]["edit_action_count"], 1)
        self.assertIn("selected 1/2 trajectories", result.stderr)
        self.assertEqual(len(sft_rows), 1)
        self.assertEqual(sft_rows[0]["source"], str(good_path))

    def test_pair_manifest_subcommand_builds_preference_pairs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            metrics_path = Path(temp_dir) / "metrics.csv"
            metrics_path.write_text(
                "\n".join(
                    [
                        "instance_id,model,resolved,source_url,total,tool_call_count,edit_action_count,test_action_count,error_observation_count,repeated_action_ratio",
                        "repo__issue-1,model-a,true,https://example/good,40,20,3,2,1,0.0",
                        "repo__issue-1,model-b,false,https://example/bad,80,50,4,3,9,0.2",
                        "repo__issue-2,model-a,true,https://example/only-good,30,12,2,1,0,0.0",
                    ]
                ),
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, "trajectory_metrics.py", "pair-manifest", str(metrics_path)],
                check=True,
                capture_output=True,
                text=True,
            )

        pairs = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["instance_id"], "repo__issue-1")
        self.assertEqual(pairs[0]["chosen"]["source"], "https://example/good")
        self.assertEqual(pairs[0]["rejected"]["source"], "https://example/bad")
        self.assertIn("wrote 1 preference pairs", result.stderr)

    def test_real_swebench_samples(self) -> None:
        expected_counts = {
            "20260217_mini-v2.0.0_claude-4-5-opus-high__astropy__astropy-12907.traj.json": {
                "system": 1,
                "user": 1,
                "assistant": 32,
                "tool": 32,
                "exit": 1,
                "total": 67,
            },
            "20260217_mini-v2.0.0_gemini-3-flash-high__astropy__astropy-12907.traj.json": {
                "system": 1,
                "user": 1,
                "assistant": 38,
                "tool": 37,
                "exit": 1,
                "total": 78,
            },
            "20260217_mini-v2.0.0_minimax-2-5-high__astropy__astropy-12907.traj.json": {
                "system": 1,
                "user": 1,
                "assistant": 63,
                "tool": 62,
                "exit": 1,
                "total": 128,
            },
            "20260217_mini-v2.0.0_claude-4-6-opus__astropy__astropy-12907.traj.json": {
                "system": 1,
                "user": 1,
                "assistant": 36,
                "tool": 35,
                "exit": 1,
                "total": 74,
            },
            "20260219_mini-v2.0.0_gpt-5-2-codex__astropy__astropy-12907.traj.json": {
                "system": 1,
                "user": 1,
                "assistant": 20,
                "tool": 24,
                "exit": 1,
                "total": 47,
            },
        }

        sample_dir = Path("data/samples")
        missing_samples = [name for name in expected_counts if not (sample_dir / name).exists()]
        if missing_samples:
            self.skipTest(f"real SWE-bench samples have not been downloaded: {missing_samples}")

        for filename, expected in expected_counts.items():
            with self.subTest(filename=filename):
                counts = trajectory_metrics.process_source(str(sample_dir / filename))
                for role, count in expected.items():
                    self.assertEqual(counts[role], count)


if __name__ == "__main__":
    unittest.main()
