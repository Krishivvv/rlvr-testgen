# Cross-backend check: Kaggle process sandbox vs laptop Docker sandbox

| Sample | Kaggle sandbox | Compared fields | Identical |
| ------ | -------------- | --------------- | --------: |
| B0 CPU smoke, all 6 completions (`../cpu_smoke/`) | process, host interpreter | reward, stage, passed, failed, branch coverage, mutation score | 6 / 6 |
| B1 full, shard 0: 60 completions drawn at random (seed 20261027) from 1,170 | process, host interpreter (Kaggle's python lacked `ensurepip`, so the clean venv was not built; the manifest records this) | the same fields, plus mutants killed | **60 / 60** |

The Docker re-scores of the 60 are in `b1_shard0_sample60_docker_records.jsonl`. The Kaggle originals are in that shard's run directory.

**Reading:** on 66 completions, the degraded sandbox measured exactly what the reference Docker sandbox measured. This supports using the process-scored records alongside Docker-scored ones. It is a sample, not a proof: an adversarial completion that probes the environment, for example by importing a package present only on the Kaggle host, could behave differently. That is why later shards use the clean venv (`7d64c87`).
