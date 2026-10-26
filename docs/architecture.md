# Architecture (as implemented, 27 October 2026)

These diagrams describe the code in `src/rlvr_testgen/` as it stands, not the original plan. Components marked *not executed* exist as code but have never been run.

## 1. Context

```mermaid
flowchart LR
    R([Researcher]) -->|configs| SYS[RLVR-TestGen]
    HF[(Hugging Face<br/>MBPP, HumanEval, Qwen GGUF)] -->|offline download| SYS
    PKG[(Installed package source<br/>CPython stdlib, requests)] -->|verbatim harvest| SYS
    SYS -->|untrusted test code| DK[[Docker sandbox<br/>no network, read-only, capped]]
    DK -->|exit statuses + counts| SYS
    SYS -->|records, summaries, evidence| FS[(docs/evidence,<br/>experiments/runs)]
    SYS -.->|not executed| GPU[[Free hosted GPU<br/>Kaggle / Colab]]
```

Generated code crosses the trust boundary to exactly one place, the sandbox (SRS §4.2.1). No component in the orchestrating process imports or executes it (FR-SX-07). The structural analyser only parses it.

## 2. Containers and modules

```mermaid
flowchart TB
    subgraph data[data/]
        schema[schema.py<br/>TestGenExample + provenance]
        loaders[loaders.py]
        validation[validation.py<br/>reference verification]
    end
    subgraph metrics[metrics/]
        extraction[extraction.py]
        structure[structure.py<br/>7 FR-SA-04 detectors]
        operators[operators.py<br/>catalogue v1 = Appendix A]
        mutation[mutation.py<br/>engine, cache, scoring]
        isolation[isolation.py<br/>forked runs]
        combined[combined.py<br/>one-container path]
        execution[execution.py]
        coverage[coverage.py]
        harness[harness.py]
    end
    subgraph rewards[rewards/]
        config[config.py<br/>YAML, digest]
        base[base.py<br/>components, penalties]
        composite[composite.py]
        audit[audit.py<br/>15 attacks]
    end
    subgraph eval[eval/ + models/]
        generator[models/generator.py]
        prompts[eval/prompts.py]
        evalh[eval/harness.py]
    end
    subgraph training[training/ + analysis/]
        ckpt[checkpointing.py]
        monitor[monitor.py]
        grpo[grpo.py - train() not executed]
        hacking[analysis/hacking.py]
    end
    sandbox[sandbox/executor.py + result.py]

    composite --> extraction & structure & combined & mutation & config & base
    combined --> isolation & mutation & harness --> sandbox
    mutation --> operators & isolation
    execution & coverage --> harness
    evalh --> composite & prompts & generator
    grpo --> composite
    validation --> sandbox
```

Rules visible in the graph:

- The metric modules never call each other. Composition happens in `combined.py` (measurement) and `composite.py` (reward).
- `structure.py` and `extraction.py` need no container.
- Everything that runs code goes through `sandbox/`.

## 3. One reward computation

```mermaid
sequenceDiagram
    participant T as Trainer / harness
    participant R as CompositeReward
    participant A as Structural analyser
    participant C as MutantCache
    participant S as Container (one per reward)
    participant P as In-container parent
    participant K as Forked child
    T->>R: score(completion, function)
    R->>A: extract code, cap tests, inventory
    alt empty / unparseable / no tests
        R-->>T: short-circuit stage recorded, components not evaluated
    else valid
        R->>C: mutant set for (digest, catalogue, max)
        R->>S: one container: target, suite, mutants, runner
        S->>P: run
        P->>K: fork: suite vs reference under coverage
        K-->>P: exit status + counts over a pipe (stdout is /dev/null)
        loop each mutant, only if every test passed
            P->>K: fork: suite vs mutant, timer enforced by parent
            K-->>P: exit status only
        end
        P->>P: SIGKILL every other process, then write one report
        S-->>R: report, trusted only if the runner exited 0
        R-->>T: scalar + raw and weighted terms + penalties + config digest
    end
```

## 4. Evaluation run (FR-EV-01)

```mermaid
flowchart LR
    cfg[configs/eval/*.yaml] --> sel[seeded hash-ranked task selection]
    sel --> prm[prompt + training-split exemplars]
    prm --> gen[generator: n samples]
    gen --> rew[CompositeReward]
    rew --> rec[(records.jsonl<br/>append-only, resumable)]
    rec --> sum[summary.json<br/>per split: mean ± sd, pass@k]
    sum --> res[scripts/make_results.py --> docs/results.md]
```
