# Cross-backend check: Kaggle process sandbox vs laptop Docker sandbox

| Sample | Kaggle sandbox | Compared fields | Identical |
| ------ | -------------- | --------------- | --------: |
| B0 CPU smoke, all 6 completions (`../cpu_smoke/`) | process, host interpreter | reward, stage, passed, failed, branch coverage, mutation score | 6 / 6 |
| B1 full, shard 0: 60 completions drawn at random (seed 20261027) from 1,170 | process, host interpreter (Kaggle's python lacked `ensurepip`, so the clean venv was not built; the manifest records this) | the same fields, plus mutants killed | **60 / 60** |

The Docker re-scores of the 60 are in `b1_shard0_sample60_docker_records.jsonl`. The Kaggle originals are in that shard's run directory.

**Reading:** on 66 completions, the degraded sandbox measured exactly what the reference Docker sandbox measured. This supports using the process-scored records alongside Docker-scored ones. It is a sample, not a proof: an adversarial completion that probes the environment, for example by importing a package present only on the Kaggle host, could behave differently. That is why later shards use the clean venv (`7d64c87`).

## GPU runs (4 Nov 2026): 200 more records

40 completions drawn at random (seed 20261104) from each of B0, B1, B2, B3 and B4 on the T4 build were re-scored under Docker on the laptop (`gpu_runs_check.json`).

- **First pass: 195 of 200 identical.** The 5 differences were all Docker runs killed by a signal (exit 137), in B0 and B1 only. They happened because other commands were started during the check: the sandbox tests and the demo clean up "orphaned" containers on start, and that killed live ones.
- **Re-scored alone: all 5 identical to Kaggle.** So **200 of 200** match, and with the earlier 66, **266 of 266**.
- **The real runs were not affected.** The Docker-scored runs (B0 shard 3 and both pilots) have 0 signal kills, and the process-sandbox sweep is limited to each worker's own user.

## Higher-rate runs (5 Nov 2026): 160 more records

40 completions drawn at random (seed 20261104) from each of B3+ and B4+, seeds 1 and 2, were re-scored under Docker on the laptop (`gpu_runs_check.json`). **160 of 160** are identical, which makes **426 of 426** in total.

**Hazard to remember:** do not start the tests or the demo while Docker scoring is running.
