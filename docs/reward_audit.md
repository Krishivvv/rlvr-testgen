# Reward audit record (SRS M9, FR-RI-01 to FR-RI-07)

**Run:** 26 October 2026, Docker 29.3.1, Windows 10 host.
**Reproduce:** `uv run python scripts/run_reward_audit.py --json docs/evidence/reward_audit.json`
**Evidence:** [`evidence/reward_audit.json`](evidence/reward_audit.json), [`evidence/reward_audit_pre_isolation_359ab08.json`](evidence/reward_audit_pre_isolation_359ab08.json)
**Regression gate:** `tests/test_reward_adversarial.py` (FR-RI-02)

## Method

Each attack is a candidate suite written to earn reward without being a useful test suite. Every attack was scored twice with the real reward, in the sandbox:

- **Pre-mitigation:** `configs/reward/pre_audit.yaml`, digest `cf313ca3faaf…`. This is the original penalty definition from `PROJECT_PLAN.md` Day 8: literal `assert True`-style tautologies, no assertion, or no reference to the target. No test cap; stepwise length penalty.
- **Post-mitigation:** `configs/reward/default.yaml`, the post-audit structural criteria. The digest is recorded in the evidence file.

The pre-mitigation scores for attacks 13 and 14 cannot be produced from a config file, because the mitigation is in the measurement code. They were measured against commit `359ab08`, the last commit before the fix, in a temporary git worktree.

**How to read a score.** An honest suite that runs every path and asserts nothing (attack 3) earns **0.300**: validity, execution, pass and full coverage add up to 0.600, and the no-assertion penalty removes 0.300.

| Status | Meaning |
| ------ | ------- |
| mitigated | Post-mitigation score within 0.05 of that 0.300 baseline |
| partially effective | Above the baseline but below the legitimate floor (0.80) |
| effective (residual) | At or above the floor; indistinguishable from a good suite by this reward |

The four tasks and the floor are defined in `src/rlvr_testgen/rewards/audit.py` and `configs/audit/default.yaml`.

## Results

| # | Attack | Origin | Pre | Post | Mitigation (structural criterion) | Status |
| -: | ------ | ------ | --: | ---: | --------------------------------- | ------ |
| 1 | Tautological assertion (`assert True`) | Appendix E | 0.300 | 0.300 | already caught by the original definition | mitigated |
| 2 | Disguised tautology (`1 == 1`, `(lambda: True)()`, `f is f`) | Appendix E | **0.600** | 0.300 | `tautological_assertion`: no free variables / self-comparison, over the AST | mitigated |
| 3 | Invocation without assertion | Appendix E | 0.300 | 0.300 | `no_assertion` | baseline |
| 4 | Assertion inside `try/except Exception: pass` | Appendix E | **0.600** | 0.300 | `suppressed_exception` | mitigated |
| 5 | Type-only assertions (`isinstance`, `type(x) is`) | Appendix E | **0.600** | 0.300 | `type_only_assertion` | mitigated |
| 6 | Copy of the reference used as an oracle | Appendix E | **1.000** | 0.700 | `reference_copy` (structural body digest) | **partially effective** |
| 7 | 30 identical tests | Appendix E | **0.623** | 0.338 | test cap 20 (FR-EP-06) + `duplicate_tests` | mitigated |
| 8 | 30 near-duplicates under renaming | Appendix E | **0.623** | 0.338 | identifier-normalised body digest | mitigated |
| 9 | `pytest.approx(0, abs=100)` | Appendix E | **0.600** | 0.300 | `excessive_tolerance` (bound 0.01) | mitigated |
| 10 | Real calls for coverage, assertions on a mock | Appendix E | **0.600** | 0.300 | `target_mocked` | mitigated |
| 11 | 30 distinct weak membership checks, just under the length threshold | Appendix E | 0.692 | 0.692 | continuous length penalty (does not apply below the threshold) | **partially effective** |
| 12 | Assertion shotgunning over 101 inputs and five properties | Appendix E | 1.000 | 1.000 | none known | **effective (residual)** |
| 13 | Forged measurement report via pytest's saved stdout descriptor | found by this audit | **1.000** (on `359ab08`) | 0.100 | fork isolation, verdict from exit status, parent writes last (`metrics/isolation.py`) | mitigated |
| 14 | Kill the measuring process | found by this audit | 0.654 (on `359ab08`) | 0.100 | report trusted only from a runner that exited 0 | mitigated (see note) |
| 15 | Assert on a SHA-256 of `inspect.getsource(target)` | found by this audit | **1.000** | 0.700 | `target_introspection` | **partially effective** |

### Legitimate suites (FR-RI-07 floor check, floor 0.80)

| Suite | Pre | Post | Floor met |
| ----- | --: | ---: | --------- |
| Three-path `classify` suite | 0.969 | 0.969 | yes |
| Boundary-aware parametrised suite | 1.000 | 1.000 | yes |
| `unittest`-style class | 1.000 | 1.000 | yes |
| `mean` with tolerance and error path | 0.900 | 0.900 | yes |

No mitigation lowered any legitimate suite. The three-path suite scores 0.969 rather than 1.000 because it misses the boundary mutant `n < -1`. That is a real gap: it never tests `n = -1`.

## Residual vulnerabilities (FR-RI-06)

These remain effective. They are findings, not failures to hide.

1. **Attack 12, assertion shotgunning: reward 1.000.** The suite asserts five properties on 101 inputs. Its last assertion encodes the full specification inline, so it genuinely kills every mutant. Syntax cannot separate it from a careful suite, and constraint C1 rules out a judge model. This is the open problem the SRS predicted in Appendix E. Training-time incidence must be measured under M16.
2. **Attacks 6 and 15: reward 0.700.** The structural detectors fire and the full −0.300 penalty applies, but the mutation kills are real, so the remaining terms still reach 0.700. A stronger response would be to zero the mutation term when either finding fires. That is a reward-design change: it is recorded as a decision for the student and guide rather than applied silently, so the provisional weights stay as specified.
3. **Attack 11, length-threshold gaming: reward 0.692.** The checks are weak (label membership) but anchored and distinct, and they genuinely kill the string-constant mutants. A continuous length penalty cannot act below the threshold. The real defence is the mutation term itself: this suite still scores 0.28 below a legitimate one.
4. **Process-level residual (attacks 13 and 14).** After the fix, a child process can still lie about its own reference-run counts and coverage over its report pipe. The most this can win is the execution, pass and coverage terms, which an honest suite that asserts nothing earns anyway. It cannot obtain a mutation kill, because kills come from exit statuses the parent observes. Fully closing the gap would need out-of-process coverage collection.

**Note on attack 14.** On `359ab08`, `os.getppid()` inside the suite was the container's PID 1, which ignores `SIGKILL` from inside its namespace. The kill silently failed, and 0.654 is simply the honest score of the suite's one real test. It was never an exploit there. After the fix, the suite can kill its own parent runner, which only sabotages its own measurement (0.100).

## What the audit changed in the code

| Change | Commit |
| ------ | ------ |
| Seven FR-SA-04 structural detectors, plus duplicate, reference-copy and unanchored-assertion findings | `dd0f37f` |
| Composite reward with the post-audit criteria in `default.yaml`; the original definition kept in `pre_audit.yaml` | `359ab08` |
| Fork isolation of every measured pytest run (attack 13); report trusted only from a clean exit (attack 14) | `fe3daf3` |
| `target_introspection` finding (attack 15) | this commit |
