"""Make a small TEST batch from your own train.txt, to try the Jenkins loop end to end.

    python scripts/make_test_batch.py train.txt data/batch_test.csv 1000

Use a name other than batch_01.csv: the grader's batch is called batch_01, and
trained_on_batch must CHANGE when the grader's push gets deployed.
"""
import csv
import random
import sys

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ids = [l.strip() for l in open(src) if l.strip()]
rows = random.Random().sample(ids, n)
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "label"])
    for i in rows:
        w.writerow([i, i.split("/")[0]])
print(f"wrote {n} rows to {dst}")
