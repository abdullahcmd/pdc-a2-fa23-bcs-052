# PDC Assignment 2: Food-101 multi-GPU training, Docker serving, Jenkins retraining

A ResNet-50 fine-tuned on Food-101 (Kaggle, GPU T4 x2), served by a FastAPI app in a Docker
container on a cloud VM. A Jenkins Freestyle job retrains and redeploys it automatically whenever a
new `data/batch_XX.csv` is pushed.

```
git push data/batch_01.csv
   -> GitHub webhook -> Jenkins (GitHub hook trigger)
        1. git diff HEAD~1 HEAD -- data/            find the batch (none -> stop)
        2. kaggle datasets version                  batch -> private dataset <user>/food101-batches
        3. kaggle kernels push (T4 x2) + poll       kaggle/train.py loads model.pt, 5 epochs on
                                                    batch + 30,000 random train.txt images, evaluates on test.txt
        4. kaggle kernels output                    model.pt + metrics.json
        5. gate: new accuracy > curl $APP_URL/accuracy ?
             yes -> new ckpt dataset version, docker build, push :latest + :build-N, replace container,
                    "model deployed"
             no  -> "model rejected" (nothing changes, build is green)
```

## Layout

| Path | Purpose |
|---|---|
| `config/<roll>.json` | my personal split config (from email) |
| `split.py` | unchanged instructor script (Appendix A) |
| `data/` | batches (`batch_01.csv`: `image_id,label`) |
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | training / retraining notebook (script kernel) |
| `app/main.py` | FastAPI: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | image with CPU torch, `app/main.py`, `model.pt`, `metrics.json` |
| `jenkins/build.sh` | the "Execute shell" build step of the Jenkins job |
| `scripts/` | `part1.sh` (first training), `vm_setup.sh`, `make_test_batch.py` |

`/accuracy` reads `metrics.json`, which is written by `train.py` and copied into the image, so it always
describes the model that is served. `gpus` and `train_minutes` are copied from the previous
`metrics.json` on every retrain, so they keep describing the first full training run.

## Runbook

### 0. Accounts (do early)
Kaggle (phone-verified, for GPU + internet), GitHub, Docker Hub (create a **public** repo `<roll>-food101`
and an access token), AWS. Add `qasimalik@gmail.com` as collaborator on the GitHub repo `pdc-a2-<roll>`.

### 1. Repo
Put `config/<roll>.json` in place and push to GitHub (branch `main`).

### 2. First training (Part I) - on your laptop
```bash
pip install kaggle six
export KAGGLE_USERNAME=abdullahnick98 KAGGLE_API_TOKEN=<token from kaggle.com/settings/api>
scripts/part1.sh datasets     # creates private datasets food101-batches and food101-ckpt (placeholders)
scripts/part1.sh train        # runs kaggle/train.py on T4 x2 (~1.5 h incl. 1-GPU/2-GPU benchmark), downloads out/
```
`train.py` finds no `model.pt` in the checkpoint dataset, so it does the *first run*: all of `train.txt`,
18 epochs, evaluates on `test.txt`, writes `model.pt`, `metrics.json`, `bench.json`.
Check the printed line `CHECK gpus==2, 30<=train_minutes<=90, accuracy>=0.70 : OK`.
If `train_minutes` is outside 30-90, change `EPOCHS_FIRST` (15-20) in `kaggle/train.py` and run it again.
The Kaggle log has `GPU count: 2` and the `BENCH ...` lines for the report's Speedup section.

```bash
scripts/part1.sh ckpt         # publishes out/model.pt + metrics.json as the checkpoint dataset (so retrains start from it)
```

### 3. VM (AWS EC2)
Ubuntu 22.04/24.04, **t3.medium (4 GB) or bigger**, 30 GB disk, Elastic IP. Security group inbound:
22 (your IP), **8080** (Jenkins + GitHub webhook), **8000** (web app).
```bash
scp scripts/vm_setup.sh ubuntu@<ip>:~ && ssh ubuntu@<ip> bash vm_setup.sh
```
Deploy the first model (copy `out/model.pt` and `out/metrics.json` to the VM, clone the repo next to them):
```bash
git clone https://github.com/<gh-user>/pdc-a2-<roll>.git && cd pdc-a2-<roll>
cp ../model.pt ../metrics.json .
docker build -t <dh-user>/<roll>-food101:latest -t <dh-user>/<roll>-food101:build-0 .
docker login -u <dh-user>        # paste the access token
docker push <dh-user>/<roll>-food101:latest && docker push <dh-user>/<roll>-food101:build-0
docker run -d --name food101 --restart always -p 8000:8000 <dh-user>/<roll>-food101:latest
curl http://<ip>:8000/accuracy
```

### 4. Jenkins (http://\<ip\>:8080)
1. Unlock, install the suggested plugins, set *Manage Jenkins -> System -> Jenkins URL* to `http://<ip>:8080/`.
2. *Manage Jenkins -> Credentials -> Global*: Secret text `kaggle-username`, Secret text `kaggle-token`, Username with password `dockerhub` (Docker Hub user + token).
3. New item -> **Freestyle project** `food101-pipeline`.
   - Source Code Management: Git, `https://github.com/<gh-user>/pdc-a2-<roll>.git`, branch `*/main`.
   - Build Triggers: **GitHub hook trigger for GITScm polling**.
   - Build Environment: *Use secret text(s) or file(s)*: `KAGGLE_USERNAME` <- kaggle-username, `KAGGLE_API_TOKEN` <- kaggle-token, *Username and password (separated)* `DOCKERHUB_USER` / `DOCKERHUB_TOKEN` <- dockerhub.
   - Build Steps: **Execute shell**, paste the whole of `jenkins/build.sh`.
4. GitHub repo -> Settings -> Webhooks -> Add: `http://<ip>:8080/github-webhook/`, content type `application/json`, event *push*.
5. *Manage Jenkins -> Security -> Authorization*: **Logged-in users can do anything** + tick **Allow anonymous read access**.

### 5. Test the whole loop before submitting
```bash
# train.txt is already in out/ from step 2 (or run split.py yourself on a local Food-101 copy)
cp out/train.txt .
python scripts/make_test_batch.py train.txt data/batch_test.csv 1000
git add data/batch_test.csv && git commit -m "test batch" && git push
```
Use `batch_test.csv`, **not** `batch_01.csv` (the grader's batch is `batch_01`; `trained_on_batch` must change when it deploys).
Watch the build: expect "model deployed" or "model rejected" at the end of the console log. A push without a
batch file ends with "nothing to do". To see both outcomes: stop the container (`docker stop food101`) and push a batch
(app down counts as accuracy 0, so it deploys); push another batch right after (usually rejected).

### 6. Until grading is over
Keep the VM, the `food101` container and Jenkins running.

## Checks the grader makes
`/accuracy` fields and `student_id`; `gpus == 2`, `30 <= train_minutes <= 90`; 200 `/predict` calls on `test.txt`
(accuracy >= 0.65 and within 8 points of the reported one); Docker Hub `latest` + versioned tag;
after the push either (accuracy up, new `model_version`/`trained_on_batch`, new image, log says "model deployed")
or (everything unchanged, log says "model rejected").

