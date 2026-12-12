"""Food-101 fine-tuning script (runs as a Kaggle script kernel on GPU T4 x2).

Two cases, decided automatically:

  FIRST RUN   no model.pt in the checkpoint dataset
              -> ImageNet-pretrained ResNet-50, trained on ALL of train.txt
                 for EPOCHS_FIRST epochs on every visible GPU (DataParallel).
                 Also times one epoch on 1 GPU and on 2 GPUs (bench.json).

  RETRAIN     model.pt exists in the checkpoint dataset
              -> load it and train EPOCHS_RETRAIN epochs on the new batch rows
                 (labels taken from the CSV 'label' column) plus REPLAY_N
                 random images from train.txt (stops catastrophic forgetting).

Both cases finish with a top-1 evaluation on test.txt (never trained on) and
write model.pt + metrics.json to the working directory (= kernel output).

Inputs (all mounted under /kaggle/input):
  * dansbecker/food-101        the images (stay on Kaggle)
  * <user>/food101-batches     split.py + config/<roll>.json + data batch csv
  * <user>/food101-ckpt        model.pt + metrics.json of the deployed model

Local smoke test (no GPU, fake data):  SMOKE=1 KAGGLE_INPUT=... WORK_DIR=... python train.py
"""
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------------------------------------------- settings
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
SMOKE = os.environ.get("SMOKE") == "1"          # tiny CPU run, for testing only

BATCH_SLUG = "food101-batches"                  # must match the dataset slugs
CKPT_SLUG = "food101-ckpt"                      # created by scripts/part1.sh

EPOCHS_FIRST = 20                               # assignment: 15-20 epochs
EPOCHS_RETRAIN = 5                              # assignment: 5 more epochs
REPLAY_N = 30000                                # random train.txt images on retrain
BUDGET_MIN_FIRST = 80                           # first run must stay inside the 30-90 min window
RUN_BENCH = True                                # time 1 epoch on 1 GPU and 2 GPUs

IMG = 224
PER_GPU_BS = 96
LR_FIRST, LR_RETRAIN = 0.012, 0.002             # backbone LR (head gets x5)
WD = 1e-4
CACHE = Path(os.environ.get("CACHE_DIR", "/tmp/food256"))   # local copy, short side 256
SHORT = 256


def usable_cpus():
    """CPUs this container may really use (respects cgroup quota, unlike os.cpu_count)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except Exception:
        pass
    return n


NUM_WORKERS = min(usable_cpus(), 8) if not SMOKE else 0

if SMOKE:
    EPOCHS_FIRST = EPOCHS_RETRAIN = 1
    REPLAY_N, PER_GPU_BS = 48, 16

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255

sys.stdout.reconfigure(line_buffering=True)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------- locating the inputs
def walk_input():
    """Yield (dir, filenames) under /kaggle/input without descending into images/."""
    for dp, dns, fns in os.walk(INPUT, followlinks=True):
        if os.path.basename(dp) == "images":
            dns[:] = []
            continue
        yield dp, fns


def find_food_root():
    for dp, fns in walk_input():
        if os.path.basename(dp) == "meta" and "classes.txt" in fns:
            root = Path(dp).parent
            if (root / "images").is_dir():
                return root
    raise SystemExit("Food-101 (meta/classes.txt + images/) not found under " + str(INPUT))


def find_batch_dir():
    cands = [Path(dp) for dp, fns in walk_input() if "split.py" in fns]
    for c in cands:
        if BATCH_SLUG in str(c):
            return c
    if cands:
        return cands[0]
    raise SystemExit("split.py not found: is the batch dataset attached?")


def find_ckpt():
    """Directory holding model.pt of the already-deployed model, or None."""
    cands = [Path(dp) for dp, fns in walk_input() if "model.pt" in fns]
    for c in cands:
        if CKPT_SLUG in str(c):
            return c
    return cands[0] if cands else None


def load_split_module(batch_dir):
    spec = importlib.util.spec_from_file_location("split", batch_dir / "split.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_config(batch_dir):
    js = [p for p in sorted(batch_dir.glob("*.json")) if p.name != "dataset-metadata.json"]
    if not js:
        raise SystemExit("config/<roll>.json not found in the batch dataset")
    return js[0]


def read_batch(batch_dir, classes, test_set):
    """Rows of the new batch: list of (image_id, class_idx). Labels come from the CSV."""
    files = sorted(batch_dir.glob("*.csv"))
    if not files:
        raise SystemExit("retrain run but no batch csv in the batch dataset")
    c2i = {c: i for i, c in enumerate(classes)}
    md5 = hashlib.md5()
    items, skipped = [], 0
    for f in files:
        md5.update(f.read_bytes())
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                iid = (row.get("image_id") or "").strip()
                lab = (row.get("label") or "").strip()
                lab = lab if lab in c2i else lab.lower().replace(" ", "_")
                # never train on test images; skip unknown labels
                if not iid or lab not in c2i or iid in test_set:
                    skipped += 1
                    continue
                items.append((iid, c2i[lab]))
    if not items:
        raise SystemExit("batch csv has no usable rows (need columns image_id,label)")
    return items, files[-1].stem, md5.hexdigest(), skipped


# ------------------------------------------------------------- data / model
class Food(Dataset):
    def __init__(self, items, root, train):
        self.items, self.root = items, Path(root)          # root = folder with class/<id>.jpg
        self.tf = T.Compose(
            ([T.RandomResizedCrop(IMG, scale=(0.35, 1.0)), T.RandomHorizontalFlip()]
             if train else [T.Resize(256), T.CenterCrop(IMG)]) + [T.PILToTensor()]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, y = self.items[i]
        with Image.open(self.root / f"{iid}.jpg") as im:
            return self.tf(im.convert("RGB")), y


def _cache_one(job):
    src, dst = job
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        im = T.Resize(SHORT)(im.convert("RGB"))     # exactly the first step of the eval transform
        im.save(dst + ".tmp", format="JPEG", quality=95)
    os.replace(dst + ".tmp", dst)


def make_img_dir(ids, food):
    """Local resized cache if it can be built, otherwise the original images."""
    try:
        return build_cache(ids, food / "images")
    except Exception as e:                        # never let the cache kill a long run
        log(f"WARNING: cache failed ({e!r}); falling back to the original images (slower)")
        return food / "images"


def build_cache(ids, src_dir):
    """One-time pass: copy the images we need to local disk with the short side resized to 256.
    The big 512px originals are slow to decode on Kaggle's few CPU cores (~100 img/s); the
    256px copies make every later epoch cheap, so the 2 GPUs stay busy."""
    import multiprocessing as mp
    jobs = [(str(Path(src_dir) / f"{i}.jpg"), str(CACHE / f"{i}.jpg")) for i in sorted(set(ids))]
    t0, n = time.time(), len(jobs)
    log(f"caching {n} images to {CACHE} with {max(1, usable_cpus())} processes")
    with mp.Pool(max(1, usable_cpus())) as pool:
        for k, _ in enumerate(pool.imap_unordered(_cache_one, jobs, chunksize=64), 1):
            if k % 10000 == 0:
                log(f"  cached {k}/{n}  ({k / (time.time() - t0):.0f} img/s)")
    log(f"cache ready: {n} images in {time.time() - t0:.0f}s")
    return CACHE


def loader(items, root, train, bs):
    kw = dict(num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    if NUM_WORKERS:
        kw.update(persistent_workers=train, prefetch_factor=4)
    return DataLoader(Food(items, root, train), batch_size=bs, shuffle=train, drop_last=train, **kw)


def build_model(n_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def to_device(model, ngpu):
    dev = torch.device("cuda" if ngpu else "cpu")
    model = model.to(dev).to(memory_format=torch.channels_last)
    if ngpu > 1:
        model = nn.DataParallel(model, device_ids=list(range(ngpu)))
    return model, dev


def prep(x, dev):
    x = x.to(dev, non_blocking=True).float()
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x.contiguous(memory_format=torch.channels_last)


def inner(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def train_epochs(model, dev, items, root, epochs, lr, ngpu, warm_frac, tag, quick_eval=None, qe_every=0,
                 budget_s=None, min_epochs=15):
    """Train up to `epochs` epochs; returns list of per-epoch wall seconds.
    With budget_s, the epoch count is re-chosen after epoch 1 (between min_epochs and epochs) so that
    the whole loop fits in the time budget; the LR schedule follows the final count."""
    bs = PER_GPU_BS * max(ngpu, 1)
    dl = loader(items, root, True, bs)
    m = inner(model)
    head = list(m.fc.parameters())
    ids = {id(p) for p in head}
    body = [p for p in m.parameters() if id(p) not in ids]
    opt = torch.optim.SGD([{"params": body, "lr": lr}, {"params": head, "lr": lr * 5}],
                          momentum=0.9, nesterov=True, weight_decay=WD)
    state = {"epochs": epochs}
    warm = max(1, int(warm_frac * len(dl)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, state["epochs"] * len(dl) - warm))))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    times = []
    log(f"[{tag}] {len(items)} images, {len(dl)} it/epoch, batch {bs}, {epochs} epochs, gpus={ngpu}")
    ep = 0
    while ep < state["epochs"]:
        ep += 1
        epochs = state["epochs"]
        model.train()
        t0, run_loss, correct, seen = time.time(), 0.0, 0, 0
        for it, (x, y) in enumerate(dl, 1):
            x, y = prep(x, dev), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += y.size(0)
            if it % 100 == 0:
                log(f"[{tag}] ep {ep}/{epochs} it {it}/{len(dl)} loss {run_loss/seen:.3f}")
        times.append(time.time() - t0)
        log(f"[{tag}] epoch {ep}/{epochs} done in {times[-1]:.0f}s ({seen / times[-1]:.0f} img/s)  "
            f"train_loss {run_loss/seen:.3f}  train_acc {correct/seen:.3f}")
        if ep == 1 and budget_s:
            fit = int(budget_s // times[0])
            new = max(min_epochs, min(epochs, fit))
            if new != epochs:
                log(f"[{tag}] epoch 1 took {times[0]:.0f}s -> using {new} epochs (instead of {epochs}) "
                    f"to fit the {budget_s / 60:.0f}-minute budget")
                state["epochs"] = new
        if quick_eval and qe_every and ep % qe_every == 0 and ep != state["epochs"]:
            log(f"[{tag}] quick check on {len(quick_eval)} test images: "
                f"{evaluate(model, dev, quick_eval, root, ngpu):.4f}")
    return times


@torch.no_grad()
def evaluate(model, dev, items, root, ngpu):
    """Top-1 accuracy on `items` (fraction in [0, 1])."""
    model.eval()
    amp = dev.type == "cuda"
    correct = n = 0
    for x, y in loader(items, root, False, 128 * max(ngpu, 1)):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            out = model(prep(x, dev))
        correct += (out.argmax(1).cpu() == y).sum().item()
        n += y.size(0)
    return correct / n


def run_benchmark(items, root, n_classes, ngpu):
    """Wall time of ONE full epoch over `items` on 1 GPU and on all GPUs."""
    res = {}
    for g in sorted({1, ngpu}) if ngpu else []:
        model, dev = to_device(build_model(n_classes, pretrained=False), g)
        res[g] = train_epochs(model, dev, items, root, 1, 0.001, g, 0.1, f"bench-{g}gpu")[0]
        log(f"BENCH one epoch on {g} GPU(s): {res[g]:.1f} s")
        del model
        torch.cuda.empty_cache()
    out = {"images_per_epoch": len(items), "epoch_seconds": {f"{g}_gpu": round(t, 1) for g, t in res.items()}}
    if 1 in res and ngpu > 1:
        out["speedup_2gpu_vs_1gpu"] = round(res[1] / res[ngpu], 2)
        log(f"BENCH speedup {ngpu} GPUs vs 1 GPU: {out['speedup_2gpu_vs_1gpu']}x")
    (WORK / "bench.json").write_text(json.dumps(out, indent=2))


# --------------------------------------------------------------------- main
def main():
    WORK.mkdir(parents=True, exist_ok=True)
    ngpu = torch.cuda.device_count()
    torch.backends.cudnn.benchmark = True
    log(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    log(f"GPU count: {ngpu}")
    for i in range(ngpu):
        log(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    food = find_food_root()
    batch_dir = find_batch_dir()
    cfg_path = find_config(batch_dir)
    cfg = json.loads(cfg_path.read_text())
    student_id = cfg.get("student_id") or cfg_path.stem.upper()
    log(f"food-101 at {food}; config {cfg_path.name}; student_id {student_id}")

    split = load_split_module(batch_dir)
    train_ids, test_ids, _ = split.split(cfg["seed"], food, cfg["train_frac"], cfg["test_frac"])
    classes = sorted(c.strip() for c in open(food / "meta" / "classes.txt") if c.strip())
    c2i = {c: i for i, c in enumerate(classes)}
    train = [(i, c2i[i.split("/")[0]]) for i in train_ids]
    test = [(i, c2i[i.split("/")[0]]) for i in test_ids]
    log(f"split: train={len(train)} test={len(test)} classes={len(classes)}")
    (WORK / "train.txt").write_text("\n".join(train_ids))    # handy for building test batches
    (WORK / "test.txt").write_text("\n".join(test_ids))
    rng = random.Random()
    if SMOKE:
        train, test = rng.sample(train, 96), rng.sample(test, 64)

    log(f"usable CPUs: {usable_cpus()}  (os.cpu_count={os.cpu_count()}), dataloader workers: {NUM_WORKERS}")
    ckpt_dir = find_ckpt()
    t_start = time.time()
    metrics = {"student_id": student_id, "classes": classes, "arch": "resnet50"}

    if ckpt_dir is None:
        # ------------------------------------------------------ FIRST RUN
        log("MODE: first run (no model.pt in checkpoint dataset)")
        if ngpu != 2 and not SMOKE:
            raise SystemExit(f"first run must use 2 GPUs (T4 x2) but {ngpu} visible; "
                             "push the kernel with --accelerator NvidiaTeslaT4")
        img_dir = make_img_dir([i for i, _ in train + test], food)
        model, dev = to_device(build_model(len(classes), pretrained=not SMOKE), ngpu)
        quick = rng.sample(test, min(2000, len(test)))
        t0 = time.time()
        times = train_epochs(model, dev, train, img_dir, EPOCHS_FIRST, LR_FIRST, ngpu, 0.5,
                             "train", quick_eval=quick, qe_every=5,
                             budget_s=None if SMOKE else BUDGET_MIN_FIRST * 60)
        acc = evaluate(model, dev, test, img_dir, ngpu)
        minutes = (time.time() - t0) / 60
        metrics.update(accuracy=round(acc, 4), model_version="build-0", trained_on_batch="none",
                       gpus=ngpu, train_minutes=round(minutes, 1), epochs=len(times),
                       epoch_seconds=[round(t) for t in times])
    else:
        # --------------------------------------------------------- RETRAIN
        log(f"MODE: retrain (model.pt found in {ckpt_dir})")
        prev = {}
        if (ckpt_dir / "metrics.json").exists():
            prev = json.loads((ckpt_dir / "metrics.json").read_text())
        test_set = set(test_ids)
        rows, batch_name, md5, skipped = read_batch(batch_dir, classes, test_set)
        replay = rng.sample(train, min(REPLAY_N, len(train)))
        log(f"batch '{batch_name}': {len(rows)} usable rows ({skipped} skipped), "
            f"+ {len(replay)} random train.txt images")
        items = rows + replay
        img_dir = make_img_dir([i for i, _ in items + test], food)
        model = build_model(len(classes), pretrained=False)
        model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True))
        model, dev = to_device(model, ngpu)
        t0 = time.time()
        times = train_epochs(model, dev, items, img_dir, EPOCHS_RETRAIN, LR_RETRAIN, ngpu, 0.2, "retrain")
        acc = evaluate(model, dev, test, img_dir, ngpu)
        minutes = (time.time() - t0) / 60
        metrics.update(accuracy=round(acc, 4), model_version="retrain", trained_on_batch=batch_name,
                       # gpus / train_minutes always describe the FIRST full training run
                       gpus=prev.get("gpus", ngpu), train_minutes=prev.get("train_minutes", round(minutes, 1)),
                       epochs=EPOCHS_RETRAIN, retrain_minutes=round(minutes, 1),
                       batch_md5=md5, batch_rows=len(rows), replay_rows=len(replay))

    torch.save({k: v.cpu() for k, v in inner(model).state_dict().items()}, WORK / "model.pt")
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"RESULT accuracy={metrics['accuracy']}  model_version={metrics['model_version']}  "
        f"trained_on_batch={metrics['trained_on_batch']}  gpus={metrics['gpus']}  "
        f"train_minutes={metrics['train_minutes']}")
    log(f"total wall time {(time.time() - t_start) / 60:.1f} min (incl. loading + evaluation)")

    if ckpt_dir is None and RUN_BENCH:
        del model
        torch.cuda.empty_cache()
        run_benchmark(train, img_dir, len(classes), ngpu)
    log("done")


if __name__ == "__main__":
    main()
