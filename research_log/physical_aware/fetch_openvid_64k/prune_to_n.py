"""Keep only the first N clips of the fixed list in train_64k; remove every other file in that one folder."""
import csv
import os
import sys

out_dir, list_csv, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
if os.path.basename(os.path.normpath(out_dir)) != "train_64k":
    sys.exit("refusing: not the train_64k folder")
with open(list_csv, newline="", encoding="utf-8") as f:
    keep = [r["video"] for r in csv.DictReader(f)][:n]
keep = set(keep)
if len(keep) != n:
    sys.exit(f"refusing: list gave {len(keep)} names")
removed = kept = freed = 0
for e in os.scandir(out_dir):
    if not e.is_file(follow_symlinks=False):
        continue
    if e.name in keep:
        kept += 1
    else:
        freed += e.stat(follow_symlinks=False).st_size
        os.remove(e.path)
        removed += 1
print(f"[prune] kept={kept} removed={removed} freed_GB={freed / 1e9:.2f} missing={n - kept}")
