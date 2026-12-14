import io
import os
import time
from typing import Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

app = FastAPI(title="GoogLeNet Tiger Detection Service")

CLASS_NAMES = {0: "no_tiger", 1: "tiger"}
WEIGHTS_PATH = "/weights/GoogLeNet_tiger.pt"
LOCAL_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "..", "weights", "GoogLeNet_tiger.pt")

DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_weights_path() -> str:
    for path in (WEIGHTS_PATH, LOCAL_WEIGHTS_PATH):
        if os.path.exists(path):
            if os.path.getsize(path) < 1024:
                raise ValueError(f"Weights file {path} is too small (likely an unpulled Git LFS pointer). Run 'git lfs install && git lfs pull'.")
            return path
    raise FileNotFoundError(f"Weights file not found at {WEIGHTS_PATH} or {LOCAL_WEIGHTS_PATH}")


# ---------------------------------------------------------------------------
# WARM LOADING: Load model once at startup and keep resident in memory
# ---------------------------------------------------------------------------
model = None


def load_cached_model():
    global model
    if model is None:
        print("[GoogLeNet] Loading model into memory (Warm Load)...")
        m = models.googlenet(weights=None, aux_logits=False)
        m.fc = nn.Linear(m.fc.in_features, 2)
        weights_file = get_weights_path()
        state_dict = torch.load(weights_file, map_location=DEVICE)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            m.load_state_dict(state_dict["state_dict"])
        elif isinstance(state_dict, dict):
            m.load_state_dict(state_dict)
        elif isinstance(state_dict, nn.Module):
            m = state_dict
        else:
            raise ValueError("Unsupported checkpoint format")
        m.to(DEVICE)
        m.eval()
        model = m
        print("[GoogLeNet] Model ready in memory.")
    return model


@app.on_event("startup")
def startup_event():
    try:
        load_cached_model()
    except Exception as e:
        print(f"[GoogLeNet] Startup load warning (weights may mount later): {e}")


@app.get("/")
def read_root():
    return {"service": "GoogLeNet Tiger Detection", "status": "running"}


@app.get("/health")
def health_check():
    weights_found = os.path.exists(WEIGHTS_PATH) or os.path.exists(LOCAL_WEIGHTS_PATH)
    return {
        "status": "healthy" if weights_found else "warning",
        "model": "GoogLeNet",
        "is_warm": model is not None,
        "device": str(DEVICE)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

    start_time = time.perf_counter()

    try:
        m = load_cached_model()
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = m(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            pred_idx = torch.argmax(probabilities).item()
            confidence = probabilities[pred_idx].item() * 100.0

        end_time = time.perf_counter()
        inference_time_ms = round((end_time - start_time) * 1000, 2)
        pred_label = CLASS_NAMES.get(pred_idx, "unknown")
        has_tiger = bool(pred_idx == 1)

        return {
            "model_name": "GoogLeNet",
            "prediction": pred_label,
            "has_tiger": has_tiger,
            "confidence_percentage": round(confidence, 2),
            "confidence": round(confidence, 2),
            "inference_time_ms": inference_time_ms,
            "memory_used_mb": 25.0
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
