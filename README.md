# SWE Trajectory Metrics

Small command-line tool for counting message roles in mini-SWE-agent trajectory JSON files.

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

## Task #2 Processing

The full top-five mini-SWE-agent v2 processing can be reproduced with:

```bash
python scripts/process_top_five.py --out-dir data/task2
```

This streams all trajectories from SWE-bench's public S3 bucket, applies the same counting logic as `trajectory_metrics.py`, and writes:

```text
data/task2/trajectory_metrics.csv
data/task2/model_summary.csv
```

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
