# Kaggle CPU smoke run (27 Oct 2026)

`rlvr-cpu-smoke` ran `b0_full_cpu --smoke` (1 task per split, 2 samples) on a free Kaggle CPU kernel: llama.cpp b11900 with the pilots' q4_k_m GGUF (SHA-256 `cc324af0…`, the same file), then scoring in the process sandbox (code `ea550c5`).

**Cross-backend check.** The same 6 completions were re-scored on the laptop under Docker (`docker_rescore/`). All 6 records are identical in reward, short-circuit stage, passed/failed counts, branch coverage and mutation score. On this sample, the degraded process sandbox measures exactly what the Docker sandbox measures.

All 6 completions are `reference_failed`: the model's tests fail on the correct function. This is the model's real behaviour on these three tasks, and B0 is untrained.

Generation speed on a 4-core Kaggle CPU kernel is about 4 tokens/s per slot with 4 slots, similar to the laptop.
