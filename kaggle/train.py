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
import queue
import random
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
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
MIN_RES = 128                                   # lowest training resolution the time budget may use
RETRAIN_RES = 176                               # retrain at the resolution the first run ended at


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


def read_batch(batch_dir, classes, test_set, img_root):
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
                if not iid or lab not in c2i or iid in test_set or not (img_root / f"{iid}.jpg").exists():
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


class RamSource:
    """Every image we need, decoded ONCE: short side 256 -> centre crop 224 (exactly the evaluation
    transform) as one uint8 tensor [N,3,224,224] in RAM (~150 KB/image, ~14 GB for train+test).
    Kaggle's 4 slow CPU cores decode only ~130 img/s; with the images in RAM every later epoch is
    limited by the GPUs instead (random crop + flip are done on the GPU, see gpu_rrc_flip)."""

    def __init__(self, ids, src_dir):
        ids = sorted(set(ids))
        self.index = {i: k for k, i in enumerate(ids)}
        self.data = torch.empty((len(ids), 3, IMG, IMG), dtype=torch.uint8)
        kw = dict(batch_size=128, shuffle=False, num_workers=NUM_WORKERS)
        if NUM_WORKERS:
            kw["prefetch_factor"] = 2
        log(f"loading {len(ids)} images into RAM ({self.data.numel() / 2**30:.1f} GB) "
            f"with {NUM_WORKERS} workers ...")
        t0, pos, last = time.time(), 0, 0
        for x, _ in DataLoader(Food([(i, 0) for i in ids], src_dir, train=False), **kw):
            self.data[pos:pos + len(x)] = x
            pos += len(x)
            if pos - last >= 10000:
                last = pos
                log(f"  loaded {pos}/{len(ids)}  ({pos / (time.time() - t0):.0f} img/s)")
        log(f"image store ready: {len(ids)} images in {time.time() - t0:.0f}s")


class RamBatches:
    """Batches drawn from a RamSource by a background thread; augmentation happens on the GPU."""
    gpu_aug = True

    def __init__(self, src, items, bs, train):
        self.src, self.bs, self.train = src, bs, train
        self.rows = torch.tensor([src.index[i] for i, _ in items])
        self.y = torch.tensor([y for _, y in items])

    def __len__(self):
        n = len(self.rows)
        return n // self.bs if self.train else math.ceil(n / self.bs)

    def __iter__(self):
        n, nb = len(self.rows), len(self)
        order = torch.randperm(n) if self.train else torch.arange(n)
        q, stop, pin = queue.Queue(maxsize=3), threading.Event(), torch.cuda.is_available()

        def produce():
            try:
                for b in range(nb):
                    if stop.is_set():
                        return
                    sel = order[b * self.bs:(b + 1) * self.bs]
                    x = self.src.data[self.rows[sel]]
                    q.put((x.pin_memory() if pin else x, self.y[sel]))
                q.put(None)
            except BaseException as e:            # hand the error to the training loop
                q.put(e)

        threading.Thread(target=produce, daemon=True).start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass


def gpu_rrc_flip(x, res, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3)):
    """Per-sample RandomResizedCrop + horizontal flip on the GPU. x: float [B,3,H,W] -> [B,3,res,res]."""
    B, dev = x.size(0), x.device
    area = torch.empty(B, device=dev).uniform_(*scale)
    r = torch.exp(torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])))
    w = torch.sqrt(area * r).clamp(max=1.0)          # crop size as a fraction of the full image
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)  # crop centre, normalised coordinates
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    grid = F.affine_grid(theta, (B, 3, res, res), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def make_source(ids, food):
    """In-RAM store if it can be built, otherwise the original images (slow DataLoader path)."""
    try:
        return RamSource(ids, food / "images")
    except Exception as e:
        log(f"WARNING: could not build the in-RAM image store ({e!r}); using the slower DataLoader")
        return food / "images"


def loader(items, root, train, bs):
    if isinstance(root, RamSource):
        return RamBatches(root, items, bs, train)
    kw = dict(num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    if NUM_WORKERS:
        kw.update(persistent_workers=train, prefetch_factor=4)
    return DataLoader(Food(items, root, train), batch_size=bs, shuffle=train, drop_last=train, **kw)


def build_model(n_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


_AMP_PATCHED = False


def enable_amp_in_replicas():
    """nn.DataParallel runs each replica's forward in its own thread, and autocast is thread-local:
    an autocast block in the main loop does NOT reach the replicas, which then run in slow fp32
    (measured: 2 GPUs were 2x SLOWER than 1). Making the model's forward enable autocast itself fixes it."""
    global _AMP_PATCHED
    if _AMP_PATCHED or not torch.cuda.is_available():
        return
    orig = torchvision.models.ResNet.forward

    def forward(self, x):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return orig(self, x)

    torchvision.models.ResNet.forward = forward
    _AMP_PATCHED = True


def to_device(model, ngpu):
    dev = torch.device("cuda" if ngpu else "cpu")
    model = model.to(dev).to(memory_format=torch.channels_last)
    if ngpu > 1:
        enable_amp_in_replicas()
        model = nn.DataParallel(model, device_ids=list(range(ngpu)))
    return model, dev


def prep(x, dev, aug_res=None):
    x = x.to(dev, non_blocking=True).float()
    if aug_res:
        x = gpu_rrc_flip(x, aug_res)
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return x.contiguous(memory_format=torch.channels_last)


def inner(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def train_epochs(model, dev, items, root, epochs, lr, ngpu, warm_frac, tag, quick_eval=None, qe_every=0,
                 budget_s=None, min_epochs=15, start_res=None):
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
    ram = getattr(dl, "gpu_aug", False)
    state = {"epochs": epochs, "res": start_res or IMG}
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
            x, y = prep(x, dev, state["res"] if ram else None), y.to(dev, non_blocking=True)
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
            if fit < min_epochs and ram:
                # even the minimum epoch count would not fit: train at a lower resolution (cost ~ res^2).
                # Evaluation stays at 224, which works well (train-test resolution effect).
                res = int(IMG * math.sqrt(budget_s / min_epochs / times[0]) / 16) * 16
                state["res"] = max(MIN_RES, min(IMG, res))
                log(f"[{tag}] {min_epochs} epochs at {IMG}px would not fit -> training at {state['res']}px from now on")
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
        source = make_source([i for i, _ in train + test], food)
        quick = rng.sample(test, min(2000, len(test)))

        def fit_first(src):
            model, dev = to_device(build_model(len(classes), pretrained=not SMOKE), ngpu)
            times = train_epochs(model, dev, train, src, EPOCHS_FIRST, LR_FIRST, ngpu, 0.5,
                                 "train", quick_eval=quick, qe_every=5,
                                 budget_s=None if SMOKE else BUDGET_MIN_FIRST * 60)
            return model, dev, times, evaluate(model, dev, test, src, ngpu)

        t0 = time.time()
        try:
            model, dev, times, acc = fit_first(source)
        except Exception as e:
            if not isinstance(source, RamSource):
                raise
            log(f"WARNING: training from RAM failed ({e!r}); restarting with the DataLoader pipeline")
            source = food / "images"
            torch.cuda.empty_cache()
            model, dev, times, acc = fit_first(source)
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
        rows, batch_name, md5, skipped = read_batch(batch_dir, classes, test_set, food / "images")
        replay = rng.sample(train, min(REPLAY_N, len(train)))
        log(f"batch '{batch_name}': {len(rows)} usable rows ({skipped} skipped), "
            f"+ {len(replay)} random train.txt images")
        items = rows + replay
        source = make_source([i for i, _ in items + test], food)

        def fit_retrain(src):
            model = build_model(len(classes), pretrained=False)
            model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True))
            model, dev = to_device(model, ngpu)
            times = train_epochs(model, dev, items, src, EPOCHS_RETRAIN, LR_RETRAIN, ngpu, 0.2, "retrain",
                                 start_res=RETRAIN_RES)
            return model, dev, times, evaluate(model, dev, test, src, ngpu)

        t0 = time.time()
        try:
            model, dev, times, acc = fit_retrain(source)
        except Exception as e:
            if not isinstance(source, RamSource):
                raise
            log(f"WARNING: training from RAM failed ({e!r}); restarting with the DataLoader pipeline")
            source = food / "images"
            torch.cuda.empty_cache()
            model, dev, times, acc = fit_retrain(source)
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
        try:
            run_benchmark(train, source, len(classes), ngpu)
        except Exception as e:
            log(f"WARNING: benchmark failed ({e!r}); the trained model is unaffected")
    log("done")


if __name__ == "__main__":
    main()
