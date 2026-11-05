# Limitations and threats to validity

This page lists every known way the results of this project could mislead. Each claim the project makes is bounded by the items below. Read it before quoting any number.

## What has and has not been done

| Component | State on 27 Oct 2026 |
| --------- | -------------------- |
| Verifier: sandbox, structural analysis, coverage, mutation | **Implemented and tested.** Every test was run against the real Docker daemon. |
| Composite reward and adversarial audit | **Implemented and measured.** Residual attacks reported. |
| Evaluation harness and generator backends | **Implemented and tested** (stub generator, integration test). |
| B0/B1 baselines | **Full splits run** (q4_k_m on CPU), and repeated on the held-out splits at fp16 on a T4. |
| Supervised fine-tuning (B2) | **Run** on the T4, one run. |
| GRPO (B3) and ablation (B4) | **Run** with fewer than the SRS's three seeds; see `results_training.md` for how many. At the planned learning rate (5e-6) the policy barely moved (KL about 1e-4), so those runs do not properly test the reward. |
| B3/B4 at 5e-5 | **A post-hoc change,** made after seeing the result above, using training logs and validation data. Reported separately as B3+ and B4+. |
| A serving UI | **Built:** a local web app and a command-line form (FR-SR-07). The live screen runs the 4-bit build with B0 to B4+ selectable; the trained adapters are converted to run on it, which is a different build from the one evaluated. Live results are demonstrations, not measurements. |

**The real split has been seen.** It has now been reported several times, so it is evidence, not a pristine test set. Decisions were made on training logs and validation data, but the person making them had seen its results.

## Measurement validity

1. **Mutation score is a proxy (SRS A5).** It measures detection of six syntactic defect families (catalogue v1, SRS Appendix A), not real-world defects in general. A score of 0.82 does not mean "catches 82% of bugs".
2. **Equivalent mutants.** Only cheaply provable equivalent mutants are excluded. The rest place an unknown ceiling below 1.0 on attainable mutation score, unevenly across tasks.
3. **Timeouts and import failures are excluded, not counted as kills.** This is a deliberate, conservative reading of FR-MS-05 that lowers scores relative to the SRS rule (`docs/srs_reconciliation.md`).
4. **Anchoring is a dataflow approximation.** "This assertion depends on the target's result" is computed intra-function, plus one level of helper calls. Unusual code can be misjudged either way. For example, a value passed through a container mutated in place may not be tracked.
5. **Structural detectors catch what they were built to catch.** Assertion shotgunning (audit attack 12) is not detectable by syntax and still scores 1.000. Attacks 6 and 15 keep 0.700.
6. **Process-level residual.** A suite can still lie about its own reference-run counts and coverage over the report pipe. It cannot obtain a mutation kill. Out-of-process coverage would close this.
7. **Length is counted in Python lexical tokens,** not model tokens.

## Data validity

1. **Contamination (SRS A4).** MBPP and HumanEval are almost certainly in the base model's pre-training data. So is the out-of-distribution split, which is copied from the CPython standard library and `requests`. That split is outside the benchmarks; it is not unseen code.
2. **The real split was selected by the AI assistant,** not hand-curated by the student as the plan requires, and its reference tests were written for this project. Every record says so. One authored expectation was wrong and was caught by sandbox verification. The split must be reviewed by the student before it supports a reported claim.
3. **HumanEval is the validation split.** Once it is used for checkpoint selection it is no longer a clean test set.
4. **Nine duplicate implementations exist inside MBPP;** they were removed. MBPP functions are short (median 5 lines), so many have few mutation sites.

## Baseline validity

1. **Pilot sample size.** Eight tasks per split with five samples each gives wide uncertainty. Standard deviations across tasks are reported and are large. The pilot results describe base-model behaviour on that subset only.
2. **Quantisation.** The CPU baseline uses a 4-bit GGUF build of Qwen2.5-Coder-1.5B-Instruct served by llama.cpp. A transformers or GPU build may behave differently.
3. **Token budget.** A 512-token generation limit truncates some long suites, especially large `parametrize` tables. Truncation is recorded as its own category (`fenced_unclosed` extraction), not as a model-quality failure.
4. **One prompt wording per baseline.** Prompt sensitivity was not studied.

## Engineering and environment

1. **Windows host, Docker Desktop on WSL2.** Container lifecycle cost is higher than on native Linux. All latency figures are for this laptop (`docs/reward_performance.md`).
2. **CI has been written but not observed running on GitHub** (see the execution log in the progress report).
3. **Reward weights, the audit floor and the monitor thresholds are provisional.** None has been tuned against data.
4. **Hosted runs use degraded isolation (SRS A1, ADR-007).** Kaggle and Colab have no Docker, so anything scored there uses the process sandbox. On Kaggle:
   - **The network is not isolated**, because the host refuses a private namespace.
   - **World-readable host files stay readable**, because there is no separate file system.

   Every such record says `sandbox_backend: process`, and every manifest carries the isolation report. Evidence that this does not change what is measured:
   - the full sandbox, metric, reward and audit suites pass on this backend on Kaggle (214 passed);
   - re-scoring 426 sampled Kaggle completions under Docker gave identical records (`evidence/kaggle/cross_backend/`).

   That is a small sample, not a proof of equivalence.
5. **Different builds are not comparable.** The full-split baselines used the 4-bit GGUF through llama.cpp; B0 to B4 in `results_training.md` used fp16 through transformers. B0's HumanEval mutation score is 0.03 on the first and 0.15 on the second, so build or serving path matters a lot, and the two sets of numbers must not be mixed.
6. **Starting tests during Docker scoring can distort it.** The tests and the demo clean up "orphaned" containers on start, which kills live ones. This happened once, to a recheck, and was caught (`evidence/kaggle/cross_backend/`). The Docker-scored results have no such kills.
