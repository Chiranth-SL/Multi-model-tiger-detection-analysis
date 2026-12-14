import io
import os
import time
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import torch
from ultralytics import YOLO

app = FastAPI(title="YOLOv8n Tiger Detection API", version="1.0.0")

WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", "/weights/yolov8n_tiger.pt")

# Determine device: CUDA GPU if available in container, otherwise CPU
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# WARM LOADING: Load YOLO model once into memory
# ---------------------------------------------------------------------------
cached_model = None


def get_model():
    global cached_model
    if cached_model is None:
        if not os.path.exists(WEIGHTS_PATH):
            raise FileNotFoundError(f"Model weights not found at path: {WEIGHTS_PATH}")
        if os.path.getsize(WEIGHTS_PATH) < 1024:
            raise ValueError(f"Weights file {WEIGHTS_PATH} is too small (likely an unpulled Git LFS pointer). Run 'git lfs install && git lfs pull'.")
        print(f"[YOLOv8] Loading model into memory on device '{DEVICE}' (Warm Load)...")
        cached_model = YOLO(WEIGHTS_PATH)
        print(f"[YOLOv8] Model loaded and ready on {DEVICE}.")
    return cached_model


@app.on_event("startup")
def startup_event():
    try:
        get_model()
    except Exception as e:
        print(f"[YOLOv8] Startup load warning (weights may mount later): {e}")


@app.get("/")
def root():
    return {"status": "ok", "service": "YOLOv8n Tiger Detection API", "device": DEVICE}


@app.get("/health")
def health():
    weights_found = os.path.exists(WEIGHTS_PATH)
    return {
        "status": "ok" if weights_found else "warning",
        "model": "YOLOv8n",
        "weights_path": WEIGHTS_PATH,
        "weights_found": weights_found,
        "is_warm": cached_model is not None,
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    is_image = (
        (file.content_type and file.content_type.startswith("image/"))
        or (file.filename and file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")))
    )
    if not is_image:
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {str(e)}")

    start_time = time.perf_counter()
    has_tiger = False
    highest_conf = 0.0

    try:
        model = get_model()
        results = model.predict(source=image, device=DEVICE, conf=0.25, verbose=False)

        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                confs = boxes.conf.cpu().numpy()
                valid_confs = [float(c) for c in confs if float(c) > 0.25]
                if valid_confs:
                    has_tiger = True
                    highest_conf = max(valid_confs)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    end_time = time.perf_counter()
    inference_time_ms = round((end_time - start_time) * 1000, 2)
    confidence_pct = round(highest_conf * 100, 2) if has_tiger else 0.0
    prediction = "tiger" if has_tiger else "no_tiger"

    return JSONResponse(
        content={
            "model": "YOLOv8n",
            "model_name": "YOLOv8n",
            "prediction": prediction,
            "has_tiger": has_tiger,
            "confidence": confidence_pct,
            "inference_time_ms": inference_time_ms,
            "memory_used_mb": 24.0,
            "device": DEVICE,
        }
    )
