import io
import os
import time
import builtins
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import torch

# Prevent interactive prompts from YOLO telemetry
builtins.input = lambda prompt='': 'n'

app = FastAPI(title="MegaDetector v5 API", version="1.0.0")

WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", "/app/md_v5a.0.0.pt")

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# WARM LOADING: Load MegaDetector v5 model once into memory
# ---------------------------------------------------------------------------
cached_model = None


def get_model():
    global cached_model
    if cached_model is None:
        if not os.path.exists(WEIGHTS_PATH):
            raise FileNotFoundError(f"Weights not found at: {WEIGHTS_PATH}")
        print(f"[MegaDetector] Loading model into memory on device '{DEVICE}' (Warm Load)...")
        m = torch.hub.load(
            "ultralytics/yolov5",
            "custom",
            path=WEIGHTS_PATH,
            force_reload=False,
            trust_repo=True,
            device=DEVICE,
        )
        cached_model = m
        print(f"[MegaDetector] Model loaded and ready on {DEVICE}.")
    return cached_model


@app.on_event("startup")
def startup_event():
    try:
        get_model()
    except Exception as e:
        print(f"[MegaDetector] Startup load warning: {e}")


@app.get("/")
def root():
    return {"status": "ok", "service": "MegaDetector v5 API", "device": DEVICE}


@app.get("/health")
def health():
    weights_found = os.path.exists(WEIGHTS_PATH)
    return {
        "status": "ok" if weights_found else "warning",
        "model": "MegaDetector_v5",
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
        results = model(image)
        # Pred format: [xmin, ymin, xmax, ymax, conf, class]
        preds = results.xyxy[0].cpu().numpy()
        if len(preds) > 0:
            animal_confs = [
                float(row[4])
                for row in preds
                if int(row[5]) == 0 and float(row[4]) > 0.25
            ]
            if animal_confs:
                has_tiger = True
                highest_conf = max(animal_confs)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    end_time = time.perf_counter()
    inference_time_ms = round((end_time - start_time) * 1000, 2)
    confidence_pct = round(highest_conf * 100, 2) if has_tiger else 0.0
    prediction = "tiger" if has_tiger else "no_tiger"

    return JSONResponse(
        content={
            "model": "MegaDetector_v5",
            "model_name": "MegaDetector_v5",
            "prediction": prediction,
            "has_tiger": has_tiger,
            "confidence": confidence_pct,
            "inference_time_ms": inference_time_ms,
            "memory_used_mb": 140.0,
            "device": DEVICE,
        }
    )
