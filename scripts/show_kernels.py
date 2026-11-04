"""List this project's Kaggle kernels compactly (used in the presentation)."""

import csv
import io
import subprocess

out = subprocess.run(
    ["kaggle", "kernels", "list", "--mine", "--page-size", "60", "--csv"],
    capture_output=True,
    text=True,
    check=True,
).stdout
print(f"{'Kernel (private)':40s}Last run (UTC)")
print("-" * 60)
for row in csv.DictReader(io.StringIO(out)):
    if row["ref"].startswith("krishivvv/rlvr-") and "pilot" not in row["ref"]:
        print(f"{row['ref'].removeprefix('krishivvv/'):40s}{row['lastRunTime'][:16]}")
