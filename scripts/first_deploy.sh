#!/bin/bash
# Run ON THE VM (EC2 Instance Connect terminal) once, after the first Kaggle training finished
# and `scripts/part1.sh ckpt` was run on your laptop.
#
#   export KAGGLE_USERNAME=abdullahnick98 KAGGLE_API_TOKEN=<your token>
#   bash first_deploy.sh          # asks for the Docker Hub token once (docker login)
#
# It downloads model.pt + metrics.json from the finished Kaggle run, builds the image, pushes
# :latest and :build-0 to Docker Hub and starts the container on port 8000.
set -eo pipefail
: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME first}" "${KAGGLE_API_TOKEN:?export KAGGLE_API_TOKEN first}"
export KAGGLE_USERNAME KAGGLE_API_TOKEN

DH_USER=abdullahcmd
ROLL=fa23-bcs-052
IMAGE="$DH_USER/${ROLL}-food101"
REPO=https://github.com/abdullahcmd/pdc-a2-fa23-bcs-052.git
D=docker; docker ps > /dev/null 2>&1 || D="sudo docker"      # group membership applies after a new login

W="$HOME/first-deploy"; rm -rf "$W"; mkdir -p "$W"; cd "$W"
git clone -q "$REPO" repo
python3 -m venv kvenv && kvenv/bin/pip install -q kaggle six
kvenv/bin/kaggle kernels output "$KAGGLE_USERNAME/food101-train" -p out
[ -s out/model.pt ] && [ -s out/metrics.json ] || { echo "kernel output has no model.pt/metrics.json"; exit 1; }
python3 - <<'PY'
import json
m = json.load(open("out/metrics.json"))
print({k: m[k] for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")})
ok = m["gpus"] == 2 and 30 <= m["train_minutes"] <= 90 and m["accuracy"] >= 0.70 and m["model_version"] == "build-0"
print("CHECK:", "OK" if ok else "NOT OK - do not deploy yet, ask for help")
raise SystemExit(0 if ok else 1)
PY

cp out/model.pt out/metrics.json repo/
cd repo
$D build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
echo "--- Docker Hub login (username $DH_USER; paste the access token as password)"
$D login -u "$DH_USER"
$D push "$IMAGE:build-0"
$D push "$IMAGE:latest"
$D rm -f food101 2> /dev/null || true
$D run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
for i in $(seq 1 40); do
  if curl -fsS --max-time 5 http://127.0.0.1:8000/accuracy; then echo; echo "app is up"; break; fi
  [ "$i" = 40 ] && { $D logs --tail 30 food101; exit 1; }
  sleep 5
done
