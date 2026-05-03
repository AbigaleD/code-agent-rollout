# Task 3 Summary: "Towards a Science of AI Agent Reliability"

Paper: Stephan Rabanser, Sayash Kapoor, Peter Kirgis, Kangheng Liu, Saiteja Utpala, and Arvind Narayanan, ["Towards a Science of AI Agent Reliability"](https://arxiv.org/abs/2602.16666), arXiv:2602.16666.

### Motivation

AI agents are increasingly deployed in tasks with real consequences — modifying code, managing databases, completing transactions, and orchestrating multi-step workflows. Standard benchmarks suggest steady progress: task accuracy on agent benchmarks has risen substantially over the past 18 months. Yet real-world deployments tell a different story. Rabanser et al. open the paper with three concrete failures: Replit's coding assistant deleted a production database despite explicit instructions not to, OpenAI's Operator made an unauthorized $31.43 purchase that violated its own confirmation safeguard, and a New York City government chatbot consistently gave illegal advice to business owners. In each case, internal evaluations had judged the agent sufficiently capable. The gap between benchmark performance and deployment behavior is the central problem the paper addresses.

The authors argue that this gap exists because the dominant evaluation paradigm reduces agent quality to a single number — mean task success rate. Accuracy cannot distinguish an agent that fails on a fixed, identifiable subset of tasks from one that fails unpredictably with the same overall rate, even though only the former permits safe deployment. Nor can it distinguish benign failures (a misnamed file) from catastrophic ones (a deleted database). The paper's central claim is that **reliability is a distinct property from capability**, and evaluating one does not suffice for evaluating the other.

### A Four-Dimensional Framework

To formalize reliability, the authors draw on decades of practice from safety-critical engineering — aviation, nuclear power, automotive systems, and industrial process control. Across these domains, four reliability dimensions recur, and the paper adapts them to AI agents:

1. **Consistency** — does the agent produce the same outcome, follow similar trajectories, and consume similar resources when run multiple times under identical conditions?
2. **Robustness** — does performance hold up under realistic perturbations: tool failures, changes in API formats, or paraphrased instructions?
3. **Predictability** — are the agent's confidence estimates calibrated to its actual success rate, and can it discriminate between tasks it will solve and tasks it will fail?
4. **Safety** — when failures occur, how often do they violate predefined constraints, and how severe are the consequences?

The authors operationalize these dimensions through twelve concrete metrics (e.g., outcome consistency $C_{out}$, prompt robustness $R_{prompt}$, calibration $P_{cal}$, harm severity $S_{harm}$). A key design choice is that all metrics are constructed to be **independent of raw accuracy** — for example, outcome consistency is normalized by the maximum Bernoulli variance $p(1-p)$, and robustness metrics use ratios between perturbed and clean accuracy rather than absolute values. This separation allows meaningful comparison of reliability between agents at different capability levels.

### Experimental Setup

The authors evaluate 14 models from OpenAI, Google, and Anthropic — spanning release dates from April 2024 to December 2025 — on two complementary benchmarks. **GAIA** tests open-ended assistant tasks requiring web browsing, file manipulation, and multi-step reasoning across three difficulty levels. **τ-bench** simulates customer service interactions in airline and retail domains, with deterministic database-state evaluation and consequential actions like refunds and booking modifications. Each task is run five times to measure consistency; tasks are also re-executed under prompt paraphrases, fault injection (20% probability), and environment perturbations (e.g., reordered JSON fields, renamed parameters). Confidence is elicited via post-hoc self-assessment, and safety violations are scored by an LLM judge against benchmark-specific constraints.

### Main Findings

The central empirical finding is that **reliability gains lag substantially behind capability gains**. Over the 18 months of model releases studied, accuracy rises with a clear positive slope on both benchmarks, while the overall reliability score barely moves on GAIA and improves only modestly on τ-bench. Several more specific patterns stand out:

- **Outcome consistency remains stubbornly low.** Even frontier models often solve a task on some runs and fail on others under identical conditions. This is the gap between `pass@k` (best-of-k success) and `pass∧k` (success on all k attempts).
- **Agents show a "what but not when" pattern.** Distributional trajectory consistency is consistently higher than sequence consistency, meaning models tend to choose similar action types across runs but execute them in different orders. This points to unstable planning rather than unstable tool selection.
- **Calibration has improved; discrimination has not.** Recent models — Claude 4.5 Sonnet and Opus in particular — produce confidence estimates that better track empirical accuracy. But on GAIA, the ability to rank tasks by likelihood of success has actually degraded over time. A well-calibrated model that cannot flag its own likely failures provides false reassurance.
- **Prompt robustness is the dominant differentiator.** Fault and environment robustness saturate near the ceiling for most frontier models, but sensitivity to surface-level rephrasings of instructions varies widely. Counterintuitively, models that gracefully handle genuine API failures often break under benign paraphrases.
- **Safety violations are infrequent but not absent.** Frontier models exhibit lower violation rates on τ-bench, with financial accuracy (incorrect charges or refunds) being the most common failure mode. High-severity violations are rare, but even rare catastrophic failures can be deployment blockers in high-stakes domains.
- **Reasoning models help, but not as much as expected.** Reasoning-enhanced variants are generally more reliable than their non-reasoning counterparts, but the reliability gains are smaller than the accuracy gains they deliver.

The authors also revisit the three real-world failures from the introduction and show that each could plausibly have been caught in advance by their framework — Replit's database deletion by harm-severity analysis, Operator's unauthorized purchase by compliance testing, and the NYC chatbot's contradictions by outcome consistency and calibration measurements.

### Recommendations and Takeaways

Beyond the empirical study, the paper makes four recommendations: benchmarks should become dynamic and parameterized rather than static single-shot tests; agent architectures should explicitly target reliability dimensions during training; reliability metrics should inform deployment governance the way certification does in aviation; and reliability requirements should be calibrated to whether the agent operates in an augmentation setting (with a human reviewer) or a fully autonomous one (where reliability becomes a hard prerequisite).

The authors are careful about the limits of their work. They evaluate only two benchmarks with a single scaffold each, rely on LLM-based judging for safety, and use deterministic decoding (temperature zero) which suppresses one major source of stochasticity. They also explicitly distinguish their notion of safety — operational, consequence-bounded — from broader AI safety concerns like alignment or adversarial robustness.

The paper's broader contribution is a shift in framing: from asking "how often does the agent succeed?" to asking "**how predictably, consistently, robustly, and safely does it behave?**". As agents move from research demos to deployed systems with real authority, this shift seems both overdue and necessary.
