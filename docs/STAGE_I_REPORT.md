# RLVR-TestGen: Mutation-Anchored Reward Design for Automated Unit Test Generation using Reinforcement Learning with Verifiable Rewards

**Stage I report**
Krishiv Sharma · Roll No. 2023BTCSE007 · University ID JLU08441
B.Tech Computer Science and Engineering, Jagran Lakecity University, Bhopal
Guide: Dr. Dileep Kumar Singh, Faculty of Science & Technology
27 October 2026

> **About this document.** It was assembled during an autonomous completion run, by an AI assistant working from the SRS, the repository and the recorded measurements. Before submission it needs the student's review and rewriting in their own voice, and the guide's approval. Neither is implied here. Every number below is labelled as **measured** (re-run during this work, with the evidence file named), **historical** (recorded earlier and reproduced where stated), **projected** (arithmetic on measurements), or **planned**.

## Abstract

Language models asked to write unit tests reliably produce code that has the shape of a test suite, but often lacks the ability to detect defects. Code coverage, the industry's usual measure, cannot tell the two apart.

This project specifies and builds a system that trains a small code model, Qwen2.5-Coder-1.5B-Instruct, to generate tests under Reinforcement Learning with Verifiable Rewards (RLVR). The reward is computed by executing the generated tests. It is anchored on **mutation score**: the tests must pass on the correct function and fail on deliberately mutated copies of it.

Stage I delivers the verifier and the reward, with the evidence to trust them:

- a hardened Docker sandbox that contains all eight attack classes of the SRS;
- a three-split corpus of 962, 164 and 47 functions, every reference verified by execution;
- an AST-based structural analyser with seven detectors;
- a mutation engine implementing the SRS operator catalogue;
- a composite reward with a per-term breakdown;
- an adversarial audit of 15 attacks;
- an evaluation harness with pilot baselines.

On a motivating function, two suites both reach 100% statement and branch coverage, yet score 0.92 and 0.00 on mutation score (measured). The audit found and fixed two defects in the measurement itself: one let a suite forge a perfect score of 1.000, the other counted non-terminating mutants as detected. It also leaves three attacks partially effective and one fully effective, which bears directly on research question 3.

No model has been trained yet. Reinforcement learning, the supervised baseline and the ablation that would test the central hypothesis are Stage II work.

## 1. Introduction and problem statement

Unit tests are only as useful as the defects they can catch. A test that calls a function and asserts nothing executes every line, so coverage tools report 100%, yet it would pass against a function that returned garbage. Models trained to imitate code learn the *form* of tests. Nothing in that training punishes a test that cannot fail.

**The question this project asks** is whether rewarding a model with an executable measure of defect detection, the mutation score of its own tests, yields tests that detect more defects than rewarding it with coverage. The answer must come from controlled experiment rather than argument.

## 2. Related work and motivation

- **Mutation testing.** Deliberately inject small faults (mutants), then judge a test suite by how many it detects. The technique dates to the late 1970s (DeMillo, Lipton and Sayward, 1978); Jia and Harman's survey (2011) is the standard reference. Just et al. (2014) found mutant detection to be significantly correlated with real-fault detection, which supports mutants as a proxy, with caveats. Inozemtseva and Holmes (2014) found coverage not strongly correlated with test-suite effectiveness once suite size is controlled. That is the empirical basis for distrusting coverage as a terminal objective.
- **Classical test generators.** Tools such as EvoSuite (Fraser and Arcuri, 2011) and Pynguin for Python (Lukasczyk and Fraser, 2022) generate tests by search. Pynguin is the SRS's optional external baseline (B5).
- **Language models for code.** MBPP (Austin et al., 2021) and HumanEval (Chen et al., 2021) are the standard function-level benchmarks; HumanEval introduced the unbiased pass@k estimator used here.
- **Reinforcement learning with verifiable rewards.** Group Relative Policy Optimization (GRPO; Shao et al., 2024) estimates advantage from the reward spread within a group of samples and needs no critic network. DeepSeek-R1 (2025) showed large gains from verifiable rewards alone. Low-rank adaptation (LoRA; Hu et al., 2022) makes a 1.5B-parameter model trainable on a free 16 GB GPU.
- **Reward hacking.** An optimiser exploits whatever its reward actually measures (Amodei et al., 2016; Krakovna et al., 2020). A verifiable reward is objective, but objectivity does not make it unexploitable. Measuring how this one is exploited is research question 3.

## 3. Research questions and objectives

| RQ | Question | Stage I state |
| -- | -------- | ------------- |
| RQ1 | Does a mutation-anchored reward beat a coverage-anchored one at matched compute? | **Untested.** Needs the B3 vs B4 runs (Stage II). The prediction is stated in advance: B4 matches or beats B3 on coverage and is clearly worse on held-out mutation score. |
| RQ2 | Does RL beat zero-shot, few-shot and supervised fine-tuning at a matched inference budget? | Pilot B0 and B1 only |
| RQ3 | How, and how often, is a verifiable reward exploited? | Audit complete; base-model incidence measured on the pilots |
| RQ4 | Do gains transfer outside the benchmarks? | 47-function split built; review pending |

**Scope.** Python, function-level tests only. Every model-written line runs in the sandbox. No model acts as a judge in the reward (constraint C1). Free-tier compute only.

## 4. System architecture and methodology

The system has six planes (SRS §2.1): data, verification, reward, learning, evaluation and delivery. Stage I implements data, verification, reward and evaluation, plus tested learning infrastructure. One reward computation runs entirely in **one container**:

1. Extract and statically analyse the test code (no execution).
2. Run the suite against the reference under branch coverage.
3. Only if every test passed, run it against each cached mutant, each in its own forked child process.

Diagrams: `docs/architecture.md`. Design decisions: ADR-001 to ADR-006 (drafts for review).

## 5. Sandbox and security design

**Container controls.** Disposable Docker containers with:

- no network;
- a read-only root filesystem and a `noexec` tmpfs at `/tmp`;
- 512 MB of memory and no swap;
- a cap of 64 processes and 256 open files;
- all Linux capabilities dropped, a non-root user, and one CPU;
- two independent time limits.

**Measured.** All eight SRS FR-SX-10 attack classes are contained: unbounded loop, unbounded recursion, memory bomb, process bomb, network connection, write outside the working directory, read outside the working directory, and immediate interpreter exit. No container was left behind after any run.

**Two findings changed the design** (`docs/reward_audit.md`):

1. The candidate suite originally ran in the same process as the code that printed the measurement report. pytest keeps a duplicate of the real stdout, so a suite could write a forged report and exit. Demonstrated: reward **1.000** for a suite that checks nothing (measured on commit `359ab08`).
2. A clean exit with no report was treated as success.

**Fix.** Every measured pytest run is now a forked child with its output discarded. Mutant verdicts come only from exit statuses observed by the parent. The parent kills all other processes before writing its single report, and the host trusts that report only when the runner exited 0. After the fix, the forgery scores 0.100 (validity only).

## 6. Dataset construction and split limitations

Corpus version 1 (`docs/corpus_manifest.json`, `docs/datasets.md`). Every reference implementation was executed against its tests in the sandbox before admission. Duplicates were removed by normalised implementation digest: nine duplicate implementations were found **within MBPP**. A digest over the ordered task identifiers of each split is recorded.

| Split | Count | Role | Source and licence |
| ----- | ----: | ---- | ------------------ |
| MBPP | 962 | Training | Google MBPP, CC-BY-4.0 |
| HumanEval | 164 | Validation | OpenAI HumanEval, MIT |
| Real | 47 | Out-of-distribution test | Verbatim functions from the CPython 3.11 standard library (PSF-2.0) and `requests` (Apache-2.0); line range, version and licence recorded per function |

**Limitations.**

- **Contamination.** All three sources are probably in the base model's pre-training data. The real split is outside the benchmarks, not unseen code.
- **Who selected the real split.** It was chosen by the AI assistant, not hand-curated by the student as the plan intended. Its reference tests were written for this project, and one authored expectation was wrong until sandbox verification caught it. Both facts are recorded on every record, and the split awaits the student's review.

## 7. Structural validation, coverage and mutation scoring

**Structural analysis** (`metrics/structure.py`) works only on the syntax tree. Its seven SRS detections are: no assertion, no reference to the target, tautological assertion, type-only assertion, suppressed exception, excessive tolerance, and target mocked or redefined. The audit added three more findings: duplicate tests under renaming, a copy of the reference implementation, and inspection of the target's own source. Whether an assertion is "anchored" (depends on a value returned by the target) is a small dataflow analysis. Every detection has a positive and a negative test.

**Coverage** is branch coverage of the target file only, collected during the same run that measures execution. Test code therefore cannot inflate it.

**Mutation.** The catalogue follows SRS Appendix A:

| Family | Change |
| ------ | ------ |
| ROR | Relational operator replacement |
| AOR | Arithmetic operator replacement |
| CRP | Constant replacement |
| BND | Boundary shift |
| CND | Condition negation |
| SDL | Statement removal |

How mutants are selected and scored:

- each mutant makes exactly one change;
- there is no randomness anywhere;
- selection is stratified round-robin across families, capped at 20;
- four sound criteria exclude provably equivalent mutants before selection;
- mutant sets are cached by implementation digest.

**Conservative scoring rules.** A suite that fails on the correct function gets no mutation score. A mutant that never terminates or breaks the import is *excluded* rather than counted as detected, because a suite that asserts nothing would "detect" it too. Before this work, a non-terminating mutant was in fact counted as killed, because pytest swallowed the timeout. That defect was fixed, with regression tests.

**Anchoring experiment** (measured; `docs/anchoring_experiment.md`). On `classify(n)`:

| Suite | Statement coverage | Branch coverage | Mutation score |
| ----- | -----------------: | --------------: | -------------: |
| Thorough (asserts every path) | 100% | 100% | **0.92** (12/13) |
| Hollow (calls every path, asserts nothing) | 100% | 100% | **0.00** |

The historical value of 0.93 is reproduced exactly under the pre-reconciliation operator set. The single surviving mutant, `n < 0` → `n < -1`, identifies the missing test, `classify(-1)`.

## 8. Composite reward design

R = 0.10·validity + 0.10·execution + 0.20·pass-rate + 0.20·branch-coverage + 0.40·mutation-score − 0.30·triviality − 0.10·length, clamped to [0, 1].

- **Provisional weights.** The weights are the SRS Appendix B starting point. They are provisional and have not been tuned.
- **Configuration only.** Every value comes from configuration. Nothing has a default in source code, and the configuration's SHA-256 is recorded with every reward.
- **Short-circuiting.** A structural failure skips the downstream terms and marks them "not evaluated". A zero that was never computed is thus distinguishable from a measured zero.
- **Harness failures.** A sandbox failure is flagged and must not be learned from.

Exact rewards were verified on Docker:

| Suite | Reward |
| ----- | -----: |
| Perfect | 0.969 |
| Hollow | 0.300 |
| Wrong target | 0.100 |
| Fails on the correct function | 0.300 |
| Invalid syntax or empty output | 0.000 |

**Latency** (measured over 200 MBPP tasks, full path, one worker; `docs/reward_performance.md`):

| Statistic | Value |
| --------- | ----: |
| Median | 3.87 s |
| Mean | 5.65 s |
| 95th percentile | 15.7 s |

The SRS target of a 2 s median is **not met**. The tail comes from non-terminating mutants that hit their 5 s cap. *Projected:* 15.7 hours for 10,000 rewards at the mean, inside the 20-hour gate but close to it. Parallel workers and a lower per-mutant cap are the first optimisations to try.

## 9. Adversarial reward audit

Twelve SRS attacks, plus three found during the audit, were scored before and after mitigation with the real reward (`docs/reward_audit.md`).

| Outcome | Attacks |
| ------- | ------- |
| Mitigated to the honest hollow-suite level (0.30) or below | Disguised tautology, suppressed exception, type-only checks, duplicate and renamed spam, excessive tolerance, mocked target, forged report, killing the runner |
| **Partially effective** | Reference-implementation copy 0.70; implementation introspection 0.70; length-threshold gaming 0.69 |
| **Fully effective** | Assertion shotgunning 1.00, as the SRS anticipated; syntax cannot separate it from a careful suite |

No mitigation pushed a legitimate suite below the 0.80 floor; the legitimate suites scored 0.90–1.00.

Answer to RQ3 so far: **a verifiable reward is objective, not unexploitable.** The most damaging exploit found attacked the measurement process, not the reward formula.

## 10. Evaluation setup and baselines

**One harness evaluates every configuration** (`eval/harness.py`), with the same metric code as the reward. It provides:

- seeded task selection;
- few-shot exemplars from the training split only;
- append-only, resumable records;
- run IDs and configuration digests;
- unbiased pass@k, where success means a mutation score of at least 0.5.

**Baselines B0 and B1** ran as a pilot on the laptop CPU, using a free 4-bit build of the model served by llama.cpp at about 15 tokens/s, with identical decoding for both: 8 seeded tasks per split, 5 samples each, temperature 0.8, at most 512 new tokens. Results are in `docs/results.md`, generated from the stored records with a run ID on every row; see Section 11.

## 11. Results and analysis

**The verifier and the reward** (Sections 5–9) are the Stage I result. The pilot baselines describe the untrained base model. Measured pilot figures (pilot scale, wide variance):

Runs `b0_zero_shot_pilot-…-24a6c80a` and `b1_few_shot_pilot-…-c316974f` (measured; `docs/results.md`, raw records in `docs/evidence/runs/`). Mean ± standard deviation over tasks:

| Run | Split | Tasks | Cand. | Validity | Execution | Pass rate | Branch cov. | Mutation | pass@1 | pass@5 | Reward | Tokens out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 `24a6c80a` | mbpp | 8 | 40 | 0.78 ± 0.13 | 1.00 ± 0.00 | 0.20 ± 0.23 | 0.37 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.07 | 12542 |
| B0 `24a6c80a` | humaneval | 8 | 40 | 0.85 ± 0.21 | 1.00 ± 0.00 | 0.55 ± 0.25 | 0.28 ± 0.09 | 0.09 ± 0.09 | 0.10 ± 0.11 | 0.50 ± 0.53 | 0.18 ± 0.05 | 14447 |
| B0 `24a6c80a` | real | 8 | 40 | 0.72 ± 0.15 | 1.00 ± 0.00 | 0.14 ± 0.10 | 0.35 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.06 | 13300 |
| B1 `c316974f` | mbpp | 8 | 40 | 0.97 ± 0.07 | 1.00 ± 0.00 | 0.40 ± 0.34 | 0.95 ± 0.09 | 0.36 ± 0.28 | 0.38 ± 0.29 | 0.75 ± 0.46 | 0.60 ± 0.16 | 3902 |
| B1 `c316974f` | humaneval | 8 | 40 | 0.97 ± 0.07 | 1.00 ± 0.00 | 0.71 ± 0.33 | 0.94 ± 0.11 | 0.60 ± 0.30 | 0.70 ± 0.34 | 1.00 ± 0.00 | 0.76 ± 0.21 | 4599 |
| B1 `c316974f` | real | 8 | 40 | 0.95 ± 0.09 | 1.00 ± 0.00 | 0.18 ± 0.29 | 0.76 ± 0.22 | 0.14 ± 0.22 | 0.15 ± 0.23 | 0.38 ± 0.52 | 0.43 ± 0.13 | 5315 |

Incidence of exploitation and failure patterns in the base model's output (share of all 120 candidates per baseline):

| Category | B0 | B1 |
| -------- | ---: | ---: |
| no_assertion | 2% | 0% |
| no_target_reference | 2% | 0% |
| unanchored_assertion | 5% | 1% |
| target_mocked_or_redefined | 52% | 0% |
| reference_copy | 48% | 0% |
| duplicate_tests | 2% | 0% |
| fails_on_correct_implementation | 68% | 56% |
| truncated_output | 22% | 6% |
| unparseable_output | 19% | 3% |

**Reading.** Zero-shot, the base model redefines the function under test inside its own test file in about half of its samples. Its tests then check its own copy, which the analyser flags and the reward penalises. It also fails on the correct implementation in about two thirds. Its mean mutation score is 0.00 on the MBPP and real pilots.

Three training-split examples (B1) remove the redefinition entirely and raise mutation score: 0.36, 0.60 and 0.14 on the three splits. Writing assertions that are *correct* remains the main failure, at 56% of samples.

B1 is also far less diverse: shorter outputs (about 115 tokens against about 336), and identical samples in 3 of 24 tasks. That would reduce the within-group reward spread GRPO depends on.

These are pilot observations on 24 tasks per baseline, not B0/B1 as the SRS defines them.

These numbers do not answer RQ2. The full-split baselines, the supervised baseline (B2), and the trained configurations B3 and B4 are needed for that.

## 12. Limitations and threats to validity

See `docs/limitations.md`. In brief:

- **Mutation score is a proxy.** It measures six syntactic defect families, not real faults; equivalent mutants leave an unknown ceiling below 1.0.
- **Contamination.** All three splits are probably in the base model's pre-training data.
- **The real split** was selected by the assistant and is pending review.
- **Baselines are pilots** on a quantised CPU build.
- **The reward is exploitable** (Section 9), and a child process can still misreport its own reference-run counts.
- **Latency** misses the SRS target.
- **Nothing has been trained.**

## 13. Future work and conclusion

**Stage II, in order:**

1. The student reviews the real split and the guide signs off the SRS.
2. Full-split B0 and B1 on a free GPU, then freeze the evaluation protocol.
3. Supervised fine-tuning (B2) on reward-filtered data.
4. A GRPO smoke run, verified checkpoint resume, then B3.
5. The B4 ablation with three seeds each: the experiment that tests RQ1.
6. Reward-hacking incidence over training, with 50 completions read by hand.
7. Validation of mutation score against real historical faults.

**Conclusion.** Stage I built and attacked the instrument the whole project depends on. The instrument separates checking from executing where coverage cannot, and its weaknesses are now measured rather than assumed. Whether optimising against it produces better tests is the Stage II experiment. Its outcome will be reported as obtained, including if it contradicts the hypothesis.

## References

1. R. A. DeMillo, R. J. Lipton and F. G. Sayward, "Hints on Test Data Selection: Help for the Practicing Programmer," *Computer*, 11(4), 1978.
2. Y. Jia and M. Harman, "An Analysis and Survey of the Development of Mutation Testing," *IEEE Transactions on Software Engineering*, 37(5), 2011.
3. L. Inozemtseva and R. Holmes, "Coverage Is Not Strongly Correlated with Test Suite Effectiveness," *ICSE*, 2014.
4. R. Just, D. Jalali, L. Inozemtseva, M. D. Ernst, R. Holmes and G. Fraser, "Are Mutants a Valid Substitute for Real Faults in Software Testing?," *FSE*, 2014.
5. G. Fraser and A. Arcuri, "EvoSuite: Automatic Test Suite Generation for Object-Oriented Software," *ESEC/FSE*, 2011.
6. S. Lukasczyk and G. Fraser, "Pynguin: Automated Unit Test Generation for Python," *ICSE Companion*, 2022.
7. J. Austin et al., "Program Synthesis with Large Language Models," arXiv:2108.07732, 2021.
8. M. Chen et al., "Evaluating Large Language Models Trained on Code," arXiv:2107.03374, 2021.
9. Z. Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models," arXiv:2402.03300, 2024.
10. DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," arXiv:2501.12948, 2025.
11. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," *ICLR*, 2022 (arXiv:2106.09685).
12. B. Hui et al., "Qwen2.5-Coder Technical Report," arXiv:2409.12186, 2024.
13. D. Amodei et al., "Concrete Problems in AI Safety," arXiv:1606.06565, 2016.
14. V. Krakovna et al., "Specification Gaming: The Flip Side of AI Ingenuity," DeepMind blog, 2020.

The arXiv identifiers were checked against arxiv.org on 27 October 2026. The conference and journal entries are as cited in the project SRS.
