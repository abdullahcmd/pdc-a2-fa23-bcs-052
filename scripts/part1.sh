#!/bin/bash
# Part-I helper, run on YOUR laptop (needs the Kaggle CLI + credentials):
#
#   export KAGGLE_USERNAME=abdullahnick98 KAGGLE_API_TOKEN=<token from kaggle.com/settings/api>
#   (or run `kaggle auth login` once instead of exporting the token)
#   scripts/part1.sh datasets   # 1. create the two private datasets (once)
#   scripts/part1.sh fetch      # (if the run was started from the Kaggle website: wait for it + download)
#   scripts/part1.sh train      # 2. first training run on Kaggle T4 x2 (~1.5 h), downloads out/
#   scripts/part1.sh ckpt       # 3. publish out/model.pt as the checkpoint ("deployed model")
set -eo pipefail
cd "$(dirname "$0")/.."
: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME first (and KAGGLE_API_TOKEN, unless you ran: kaggle auth login)}"
export KAGGLE_USERNAME
BATCH_DS="$KAGGLE_USERNAME/food101-batches"
CKPT_DS="$KAGGLE_USERNAME/food101-ckpt"
KERNEL="$KAGGLE_USERNAME/food101-train"

meta() { printf '{"title": "%s", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$3" "$2" > "$1/dataset-metadata.json"; }
wait_ready() {
  sleep 10
  for _ in $(seq 1 120); do
    s=$(kaggle datasets status "$1" 2>&1 | tail -n 1 | tr 'A-Z' 'a-z'); echo "  $1: $s"
    echo "$s" | grep -qE '(^|[^a-z])ready([^a-z]|$)' && return 0
    sleep 10
  done; return 1
}

case "$1" in
datasets)
  rm -rf stage_batch stage_ckpt && mkdir stage_batch stage_ckpt
  cp split.py config/*.json stage_batch/ && echo "placeholder: real batches are uploaded by Jenkins" > stage_batch/README.txt
  echo "placeholder: model.pt is added after the first training run" > stage_ckpt/README.txt
  meta stage_batch "$BATCH_DS" food101-batches
  meta stage_ckpt  "$CKPT_DS"  food101-ckpt
  kaggle datasets create -p stage_batch -t
  kaggle datasets create -p stage_ckpt -t
  wait_ready "$BATCH_DS"; wait_ready "$CKPT_DS"
  ;;
train|fetch)
  [ "$1" = train ] && { kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4; sleep 45; }
  while :; do
    raw=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$(date +%H:%M) $raw"
    case "$(echo "$raw" | tr 'A-Z' 'a-z')" in
      *complete*) break ;;
      *error*|*cancel*) echo "run failed - open the kernel log on kaggle.com"; exit 1 ;;
    esac
    sleep 60
  done
  rm -rf out && mkdir out && kaggle kernels output "$KERNEL" -p out && ls -la out
  python3 - <<'PY'
import json
m = json.load(open("out/metrics.json"))
print({k: m[k] for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")})
ok = m["gpus"] == 2 and 30 <= m["train_minutes"] <= 90 and m["accuracy"] >= 0.70
print("CHECK gpus==2, 30<=train_minutes<=90, accuracy>=0.70 :", "OK" if ok else "NOT OK - adjust epochs and rerun")
PY
  ;;
ckpt)
  [ -s out/model.pt ] && [ -s out/metrics.json ] || { echo "run 'train' first"; exit 1; }
  rm -rf stage_ckpt && mkdir stage_ckpt && cp out/model.pt out/metrics.json stage_ckpt/
  meta stage_ckpt "$CKPT_DS" food101-ckpt
  kaggle datasets version -p stage_ckpt -m "first model (build-0)" -t
  wait_ready "$CKPT_DS"
  ;;
*) echo "usage: $0 datasets|train|fetch|ckpt"; exit 1 ;;
esac
