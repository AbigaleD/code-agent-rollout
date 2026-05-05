# SWE Trajectory Metrics

Command-line tooling for analyzing mini-SWE-agent / SWE-bench rollout trajectories and preparing them for downstream evaluation or training-data workflows.

The project started with role-count metrics, but now also extracts trajectory-quality signals such as tool-call density, edit/test action counts, error observations, repeated actions, context-size proxies, final patch presence, and normalized SFT JSONL records.

## Submission Contents

- **Task #1:** `trajectory_metrics.py`, with tests in `tests/test_trajectory_metrics.py` and real sample trajectories in `data/samples/`.
- **Task #2:** full-processing script in `scripts/process_top_five.py`, generated results in `data/task2/`, and report in `docs/task2_report.md`.
- **Task #3:** paper summary in `docs/task3_summary.md`.

## Repository Layout

```text
data/samples/   Committed real SWE-bench trajectories used by tests.
data/task2/     Committed CSV outputs generated for Task #2.
data/raw/       Ignored scratch/download cache; not required for reproduction.
docs/           Written reports for Task #2 and Task #3.
scripts/        Batch-processing helper for Task #2.
tests/          Unit and integration tests for the CLI.
```

The full raw trajectories for Task #2 are not committed. They are streamed from SWE-bench's public S3 bucket by `scripts/process_top_five.py`.

## Usage

Run it with one or more `.traj.json` files:

```bash
python trajectory_metrics.py path/to/trajectory.traj.json
```

It also reads from standard input when no path is provided:

```bash
cat path/to/trajectory.traj.json | python trajectory_metrics.py
```

Example output:

```text
System messages:      1
User messages:        1
Assistant messages:  32
Tool messages:       32
======================
Total messages:      66
```

The default text output follows the requested task format. If a trajectory contains additional roles, such as the `exit` message used by real mini-SWE-agent v2 submissions to store the final patch, the tool reports them as `Other messages` so the displayed role counts add up to the total.

To hide the extra role line and keep the output closer to the task example:

```bash
python trajectory_metrics.py --hide-other path/to/trajectory.traj.json
```

## Batch Output

For downstream analysis, such as computing aggregate statistics for Task #2, the tool can also emit JSON or CSV:

```bash
python trajectory_metrics.py --format json data/samples/*.traj.json
python trajectory_metrics.py --format csv data/samples/*.traj.json
```

JSON and CSV output include `system`, `user`, `assistant`, `tool`, `other`, and `total` counts. They also include an `other_roles` breakdown so non-standard roles remain visible.

Machine-readable output also includes rollout-quality metrics:

```text
trajectory_length
tool_call_count
edit_action_count
test_action_count
error_observation_count
max_context_chars
total_content_chars
assistant_to_tool_ratio
repeated_action_count
repeated_action_ratio
final_patch_exists
```

These fields are intended for trajectory filtering and diagnosis, for example identifying unusually long rollouts, high-error traces, trajectories with repeated commands, or samples that never produced a final patch.

## SFT Data Export

The CLI can export normalized system/user/assistant/tool messages as JSONL while still printing metrics:

```bash
python trajectory_metrics.py --format json --sft-output data/sft_messages.jsonl data/samples/*.traj.json
```

Each output line contains one trajectory:

```json
{"source": "data/samples/example.traj.json", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "...", "tool_calls": [{"name": "bash", "arguments": {"command": "pytest"}}]}, {"role": "tool", "content": "..."}]}
```

The exporter preserves tool-use supervision by normalizing chat-style `tool_calls` and Responses API-style `function_call` entries into bash command records. Non-training roles such as `exit` are omitted from the SFT messages.

## Task #2 Processing

The full top-five mini-SWE-agent v2 processing can be reproduced with:

```bash
python scripts/process_top_five.py --out-dir data/task2 --workers 16
```

This streams all trajectories from SWE-bench's public S3 bucket, applies the same counting logic as `trajectory_metrics.py`, and writes:

```text
data/task2/trajectory_metrics.csv
data/task2/model_summary.csv
```

`trajectory_metrics.csv` contains both role counts and the quality metrics listed above. `model_summary.csv` adds aggregate rollout diagnostics and resolved/unresolved comparisons, including mean tool calls, edit actions, test actions, error observations, repeated-action ratio, final patch rate, and separate averages for resolved versus unresolved trajectories. Use `--limit N` for a small smoke test and `--workers N` to control concurrent trajectory downloads.

The one-page report is in:

```text
docs/task2_report.md
```

## Supported Trajectory Shapes

The tool expects the mini-SWE-agent v2 trajectory shape with a top-level `messages` list. For convenience, it also accepts a JSON file that is already a top-level message list.

Real SWE-bench trajectories use at least two message encodings:

- Chat-style entries with an explicit `role` field.
- Responses API-style entries, where top-level response objects are counted as `assistant` messages and `function_call_output` entries are counted as `tool` messages.

## Real SWE-bench Sample

This repository includes five downloaded trajectories for the same SWE-bench instance, `astropy__astropy-12907`, from mini-SWE-agent v2 `bash-only` leaderboard submissions:

```text
data/samples/20260217_mini-v2.0.0_claude-4-5-opus-high__astropy__astropy-12907.traj.json
data/samples/20260217_mini-v2.0.0_gemini-3-flash-high__astropy__astropy-12907.traj.json
data/samples/20260217_mini-v2.0.0_minimax-2-5-high__astropy__astropy-12907.traj.json
data/samples/20260217_mini-v2.0.0_claude-4-6-opus__astropy__astropy-12907.traj.json
data/samples/20260219_mini-v2.0.0_gpt-5-2-codex__astropy__astropy-12907.traj.json
```

The source URL pattern is:

```text
https://swe-bench-submissions.s3.amazonaws.com/bash-only/<submission-folder>/trajs/astropy__astropy-12907/astropy__astropy-12907.traj.json
```

Run the tool against all bundled samples:

```bash
python trajectory_metrics.py data/samples/*.traj.json
```

## Tests

```bash
python -m unittest discover -s tests
```
