#!/bin/bash
# =============================================================================
# Jenkins Freestyle job  ->  Build step "Execute shell"  (paste this whole file)
#
# Build Environment -> "Use secret text(s) or file(s)" must provide:
#   KAGGLE_USERNAME, KAGGLE_API_TOKEN    (Secret text, from Jenkins Credentials;
#                                         an old-style KAGGLE_KEY works too)
#   DOCKERHUB_USER,  DOCKERHUB_TOKEN     (Username/password separated binding)
#
# One push of data/batch_XX.csv runs:
#   batch -> Kaggle dataset -> Kaggle GPU retrain -> gate -> Docker Hub -> redeploy
# =============================================================================
set -eo pipefail          # (no -x: it would echo secrets-bearing commands)

: "${KAGGLE_USERNAME:?missing Kaggle username credential}"
[ -n "${KAGGLE_API_TOKEN:-}" ] || [ -n "${KAGGLE_KEY:-}" ] || { echo "missing Kaggle token credential"; exit 1; }
: "${DOCKERHUB_USER:?missing Docker Hub credential}" "${DOCKERHUB_TOKEN:?missing Docker Hub credential}"
: "${BUILD_NUMBER:?not running inside Jenkins}"
export KAGGLE_USERNAME KAGGLE_API_TOKEN KAGGLE_KEY

# ---- settings (derived, nothing to edit) ------------------------------------
ROLL=$(basename "$(ls config/*.json | head -n 1)" .json | tr 'A-Z' 'a-z')   # e.g. fa23-bcs-001
IMAGE="$DOCKERHUB_USER/${ROLL}-food101"
BATCH_DS="$KAGGLE_USERNAME/food101-batches"      # private dataset: split.py + config + newest batch csv
CKPT_DS="$KAGGLE_USERNAME/food101-ckpt"          # private dataset: model.pt + metrics.json of the deployed model
KERNEL="$KAGGLE_USERNAME/food101-train"          # the kernel pushed from kaggle/
APP_PORT=8000                                    # host port of the web app
APP_URL="${APP_URL:-http://127.0.0.1:$APP_PORT}" # where Jenkins asks the running app for /accuracy
CONTAINER=food101
KERNEL_TIMEOUT_MIN=780                           # wait for Kaggle up to 13 h (queued or running); only a Kaggle error fails

# ---- helpers ----------------------------------------------------------------
VENV="$HOME/kaggle-venv"
if [ ! -x "$VENV/bin/kaggle" ]; then
  echo "installing Kaggle CLI into $VENV (first build only)"
  python3 -m venv "$VENV" && "$VENV/bin/pip" install -q kaggle six
fi
export PATH="$VENV/bin:$PATH"

jget() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

wait_dataset_ready() {                           # $1 = owner/slug ; waits for "ready"
  local deadline=$((SECONDS + 1200)) s
  sleep 15
  while :; do
    s=$(kaggle datasets status "$1" 2>&1 | tr -d '\r' | tail -n 1 | tr 'A-Z' 'a-z')
    echo "  dataset $1 status: $s"
    if echo "$s" | grep -qE '(^|[^a-z])ready([^a-z]|$)'; then return 0; fi
    if echo "$s" | grep -qE 'error|deleted'; then echo "dataset failed"; return 1; fi
    if [ "$SECONDS" -ge "$deadline" ]; then echo "timeout waiting for dataset"; return 1; fi
    sleep 10
  done
}

write_ds_meta() {                                # $1 = dir  $2 = owner/slug  $3 = title
  printf '{"title": "%s", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$3" "$2" > "$1/dataset-metadata.json"
}

# ---- (1) which batch file did the latest commit add or change? --------------
echo "=== [1/5] looking for a batch file in the latest commit"
if ! git rev-parse -q --verify HEAD~1 > /dev/null; then
  echo "no parent commit, nothing to do"; exit 0
fi
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '^data/[^/]+\.csv$' | tail -n 1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "latest commit does not add or change a data/*.csv batch: nothing to do"; exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "batch file: $BATCH_FILE  ($(($(wc -l < "$BATCH_FILE") - 1)) rows)  header: $(head -n 1 "$BATCH_FILE" | tr -d '\r')"

echo "=== [2/5] uploading the batch as a new version of $BATCH_DS"
rm -rf stage_batch && mkdir stage_batch
cp "$BATCH_FILE" split.py config/*.json stage_batch/
write_ds_meta stage_batch "$BATCH_DS" "food101-batches"
kaggle datasets version -p stage_batch -m "build $BUILD_NUMBER: $BATCH_NAME" -t
wait_dataset_ready "$BATCH_DS"

# ---- (2) retrain on Kaggle (GPU T4 x2) --------------------------------------
echo "=== [3/5] starting retraining on Kaggle: $KERNEL"
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
sleep 45                                          # let Kaggle register the new run before polling
deadline=$((SECONDS + KERNEL_TIMEOUT_MIN * 60)); misses=0; polls=0; last=""
while :; do                                       # queued/running -> keep waiting; only a Kaggle error fails the build
  raw=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  st=$(echo "$raw" | sed -n 's/.*has status "\(.*\)".*/\1/p' | tr 'A-Z' 'a-z')
  polls=$((polls + 1))
  if [ "$st" != "$last" ] || [ $((polls % 20)) -eq 0 ]; then echo "  [$(date +%H:%M:%S)] $raw"; fi   # log changes + every ~10 min
  case "$st" in
    *complete*) break ;;
    *error*|*cancel*) echo "Kaggle run failed ($st)"; exit 1 ;;
    "") misses=$((misses + 1))                    # Kaggle API hiccup: tolerate up to ~1 hour of them in a row
        [ "$misses" -ge 120 ] && { echo "cannot read kernel status for an hour"; exit 1; } ;;
    *) misses=0 ;;
  esac
  last="$st"
  if [ "$SECONDS" -ge "$deadline" ]; then echo "Kaggle run exceeded ${KERNEL_TIMEOUT_MIN} minutes"; exit 1; fi
  sleep 30
done

echo "=== [4/5] downloading model.pt and metrics.json"
rm -rf out && mkdir out
for try in 1 2 3 4 5; do kaggle kernels output "$KERNEL" -p out && break || { echo "  download failed (try $try), retrying"; sleep 20; }; done
ls -la out
grep -h "GPU count" out/*.log 2>/dev/null | head -n 3 || true     # proof that the run used T4 x2
grep -hE "epoch [0-9]+/[0-9]+ done|RESULT|train_minutes|using [0-9]+ epochs" out/*.log 2>/dev/null | cut -c1-200 | tail -n 12 || true   # per-epoch times for the report
[ -s out/model.pt ] && [ -s out/metrics.json ] || { echo "kernel output is missing model.pt/metrics.json"; exit 1; }
# guard against picking up the output of an older run
[ "$(jget out/metrics.json batch_md5 2>/dev/null || echo none)" = "$(md5sum "$BATCH_FILE" | cut -d' ' -f1)" ] \
  || { echo "metrics.json was not produced from this batch (stale output?)"; exit 1; }

# ---- (3) gate ----------------------------------------------------------------
echo "=== [5/5] gate: new model vs. the model that is running"
NEW_ACC=$(jget out/metrics.json accuracy)
OLD_ACC=$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null \
          | python3 -c 'import json,sys; print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
echo "$OLD_ACC" | grep -qE '^[0-9]*\.?[0-9]+$' || OLD_ACC=0
echo "running app accuracy : $OLD_ACC   (0 if the app is down)"
echo "retrained accuracy   : $NEW_ACC"

if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$OLD_ACC"; then
  echo "retrained model is not better than the running one, nothing is changed"
  echo "model rejected"
  exit 0
fi

# ---- better: publish checkpoint, build + push image, replace container -------
python3 - "$BUILD_NUMBER" "$BATCH_NAME" <<'PY'
import json, sys
p = "out/metrics.json"
m = json.load(open(p))
m["model_version"] = f"build-{sys.argv[1]}"
m["trained_on_batch"] = sys.argv[2]
json.dump(m, open(p, "w"), indent=2)
PY

echo "--- uploading model.pt as a new version of $CKPT_DS"
rm -rf stage_ckpt && mkdir stage_ckpt
cp out/model.pt out/metrics.json stage_ckpt/
write_ds_meta stage_ckpt "$CKPT_DS" "food101-ckpt"
kaggle datasets version -p stage_ckpt -m "build $BUILD_NUMBER ($BATCH_NAME) accuracy $NEW_ACC" -t
wait_dataset_ready "$CKPT_DS"

echo "--- docker build and push $IMAGE:latest and :build-$BUILD_NUMBER"
cp out/model.pt out/metrics.json .
docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
trap 'docker logout >/dev/null 2>&1 || true' EXIT
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$IMAGE:build-$BUILD_NUMBER"
docker push "$IMAGE:latest"

echo "--- replacing the running container"
docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:latest"
for i in $(seq 1 40); do                          # wait until the new app answers
  if curl -fsS --max-time 5 "$APP_URL/accuracy" 2>/dev/null; then echo; break; fi
  [ "$i" = 40 ] && { echo "new container did not become healthy"; docker logs --tail 30 "$CONTAINER"; exit 1; }
  sleep 5
done
docker image prune -f > /dev/null 2>&1 || true
echo "model deployed"
