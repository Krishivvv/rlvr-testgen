"""Print the project's source layout with file counts (used in the presentation)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES = {
    "configs": "every hyperparameter",
    "demo": "the live demo",
    "docs": "reports, ADRs, evidence",
    "kaggle": "free GPU and CPU runners",
    "notebooks": "Colab backup",
    "scripts": "run, evaluate, audit",
    "tests": "the test suite",
    "src/rlvr_testgen/sandbox": "Docker and process sandboxes",
    "src/rlvr_testgen/data": "corpus and verification",
    "src/rlvr_testgen/metrics": "coverage, structure, mutation",
    "src/rlvr_testgen/rewards": "composite reward, attacks",
    "src/rlvr_testgen/models": "model backends",
    "src/rlvr_testgen/eval": "the one evaluation path",
    "src/rlvr_testgen/training": "SFT, GRPO, monitor",
    "src/rlvr_testgen/analysis": "reward-hacking analysis",
    "src/rlvr_testgen/serving": "web API and demo pipeline",
    "frontend/src": "the web page",
}
for name, note in NOTES.items():
    path = ROOT / name
    files = [p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    print(f"{name + '/':30s}{len(files):5d} files   {note}")
