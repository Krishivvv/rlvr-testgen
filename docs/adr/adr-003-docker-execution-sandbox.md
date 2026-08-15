# ADR-003: Execution sandbox — Docker, network-disabled, resource-capped

- **Status:** Accepted
- **Date:** 2026-08-15
- **Deciders:** _TODO_

## Context

<!-- TODO: write in your own words. -->

## Alternatives considered

<!-- TODO: in-process exec(), bare subprocess, subprocess + rlimit, gVisor/Firecracker. -->

| Option | Verdict |
| ------ | ------- |
|        |         |

## Decision

<!-- TODO -->

## Consequences

<!-- TODO -->

---

<!--
SOURCE MATERIAL (yours — rewrite, do not paste):
  - roadmap_week1.md §0, ADR-003 (the non-negotiable control list)
  - roadmap_week1.md Day 2 (threat model, error taxonomy)
  - PROJECT_PLAN.md Part V, risk #5 (Docker unusable on 8 GB)

THIS ADR MUST ANSWER:
  - Why is in-process exec() never acceptable here?
  - What is the fallback if Docker proves unusable on 8 GB, and what
    isolation do you give up by taking it?

RECORD THIS DAY-1 ENVIRONMENT DECISION AS AN ACCEPTED COST:
Development is Windows-native (see README). The documented fallback path —
subprocess + resource.setrlimit + signal.alarm — is POSIX-only and does not
exist on Windows: the `resource` module is absent and signal.alarm is
unimplemented there. So on this dev machine the fallback is not
"weaker isolation", it is "no fallback". If Docker Desktop proves unworkable
on 8 GB, the mitigation is a WSL2 Ubuntu environment, not a Windows subprocess
path. Write this down now; it is exactly the kind of accepted limitation an
examiner rewards you for having anticipated.
-->
