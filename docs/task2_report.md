# Task 2 Report: mini-SWE-agent v2 Trajectory Message Counts

I processed all 2,500 trajectories for the five requested mini-SWE-agent v2 models from the SWE-bench `bash-only` leaderboard, using the message-counting tool from Task 1. Each model contributed 500 trajectories. The processed data is stored in `data/task2/trajectory_metrics.csv`, with aggregate statistics in `data/task2/model_summary.csv`.

| Model | Resolved | Mean total messages | Median | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude 4.5 Opus (high reasoning) | 76.8% | 73.41 | 64 | 125 | 223 |
| Gemini 3 Flash (high reasoning) | 75.8% | 114.24 | 110 | 166 | 320 |
| MiniMax M2.5 (high reasoning) | 75.8% | 122.89 | 106 | 212 | 503 |
| Claude Opus 4.6 | 75.6% | 61.84 | 50 | 117 | 289 |
| GPT-5-2 Codex | 72.8% | 73.88 | 66 | 122 | 252 |

The most obvious pattern is that similar leaderboard performance can come with very different trajectory lengths. Claude Opus 4.6 has the shortest average trajectory at 61.84 total messages while still resolving 75.6% of tasks. Claude 4.5 Opus high reasoning and GPT-5-2 Codex are also relatively compact, with means around 74 messages. In contrast, Gemini 3 Flash high reasoning and MiniMax M2.5 high reasoning use much longer trajectories on average, especially MiniMax, whose 90th percentile reaches 212 messages and whose longest trajectory has 503 messages. This efficiency difference matters operationally: shorter trajectories generally imply lower API cost, lower latency, and less tool-execution overhead for roughly comparable task success.

Unresolved tasks tend to have longer trajectories for every model. The difference is modest for Gemini 3 Flash, where resolved trajectories average 111.32 messages and unresolved ones average 123.37. It is much larger for MiniMax M2.5, where resolved trajectories average 110.46 messages but unresolved trajectories average 161.85. This suggests that long trajectories are often associated with difficult or unsuccessful runs, although the counts alone do not establish causality.

The role structure is also consistent across the dataset. Every trajectory contains one system message, one user message, and one `exit` message containing the final submission. Assistant and tool messages dominate the variation. For most models, average assistant and tool counts are close: Gemini averages 56.11 assistant and 55.12 tool messages, MiniMax averages 60.44 and 59.44, Claude Opus 4.6 averages 28.93 and 29.91, and GPT-5-2 Codex averages 35.04 and 35.84. Claude 4.5 Opus high reasoning is less balanced, with 32.89 assistant and 37.51 tool messages on average, but still shows the same tool-heavy interaction pattern. GPT-5-2 Codex uses a different Responses API-style encoding, but after mapping response objects to assistant messages and function-call outputs to tool messages, it fits the same aggregate pattern.
