"""Food-101 classifier service.

GET  /accuracy  -> values from metrics.json (written by the training notebook,
                   packaged into the image, so it always describes THIS model)
POST /predict   -> multipart, file field "image" -> {"label", "confidence"}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms as T

BASE = Path(os.environ.get("APP_DIR", Path(__file__).resolve().parent))
METRICS = json.loads((BASE / "metrics.json").read_text())
CLASSES = METRICS["classes"]
FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))
model = torchvision.models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(BASE / "model.pt", map_location="cpu", weights_only=True))
model.eval()

# identical to the evaluation transform used in kaggle/train.py
preprocess = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 classifier")


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="could not read the uploaded file as an image")
    with torch.inference_mode():
        probs = torch.softmax(model(preprocess(img).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}


@app.get("/")
def root():
    return {"service": "food101", "endpoints": ["/accuracy", "/predict"]}
