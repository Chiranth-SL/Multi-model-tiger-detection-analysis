"""
Tiger Surveillance Dashboard — FastAPI Backend
================================================
Serves the live surveillance UI and proxies camera frames
to all 6 model APIs concurrently.

Password-protected with HTTP Basic Auth (admin / tiger2026).
"""

import asyncio
import io
import os
import secrets
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
AUTH_USERNAME = os.getenv("AUTH_USERNAME", "admin")
AUTH_PASSWORD = os.getenv("AUTH_PASSWORD", "tiger2026")

MODEL_ENDPOINTS: List[Dict[str, str]] = [
    {"name": "YOLOv8",       "url": "http://yolo_api:8000/predict",         "type": "Detector"},
    {"name": "MegaDetector",  "url": "http://megadetector_api:8000/predict", "type": "Wildlife Detector"},
    {"name": "ResNet-18",     "url": "http://resnet_api:8000/predict",       "type": "Classifier"},
    {"name": "GoogLeNet",     "url": "http://googlenet_api:8000/predict",    "type": "Classifier"},
    {"name": "VGG-11",        "url": "http://vgg_api:8000/predict",          "type": "Classifier"},
    {"name": "SpeciesNet",    "url": "http://speciesnet_api:8000/predict",   "type": "Species Classifier"},
]

HTTPX_TIMEOUT = 30.0  # seconds per model request

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="Tiger Surveillance Dashboard", version="2.0.0")

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

security = HTTPBasic()


# ---------------------------------------------------------------------------
# Exception handler for clear debugging
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    error_trace = traceback.format_exc()
    print(f"[ERROR] Unhandled exception on {request.method} {request.url.path}:\n{error_trace}")
    return HTMLResponse(
        content=f"<h2>Internal Server Error</h2><p>{str(exc)}</p><pre>{error_trace}</pre>",
        status_code=500
    )


# ---------------------------------------------------------------------------
# Auth helper
# ---------------------------------------------------------------------------
def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = secrets.compare_digest(credentials.username, AUTH_USERNAME)
    correct_password = secrets.compare_digest(credentials.password, AUTH_PASSWORD)
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request, username: str = Depends(verify_credentials)):
    """Serve the main surveillance dashboard."""
    return templates.TemplateResponse(request=request, name="index.html", context={"request": request})


@app.get("/api/health")
async def api_health(username: str = Depends(verify_credentials)):
    """Quick health check."""
    return {"status": "ok", "models": len(MODEL_ENDPOINTS)}


@app.post("/api/predict-all")
async def predict_all(
    file: UploadFile = File(...),
    username: str = Depends(verify_credentials),
):
    """
    Receive a single camera frame, fan it out to all 6 model APIs
    concurrently, and return the combined results.
    """
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file received.")

    overall_start = time.perf_counter()

    async def query_model(client: httpx.AsyncClient, endpoint: Dict[str, str]) -> Dict[str, Any]:
        """Send the frame to one model and return a normalised result dict."""
        try:
            resp = await client.post(
                endpoint["url"],
                files={"file": ("frame.jpg", io.BytesIO(image_bytes), "image/jpeg")},
                timeout=HTTPX_TIMEOUT,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "model": endpoint["name"],
                    "type": endpoint["type"],
                    "has_tiger": data.get("has_tiger", False),
                    "confidence": data.get("confidence", data.get("confidence_percentage", 0)),
                    "prediction": data.get("prediction", "unknown"),
                    "inference_time_ms": data.get("inference_time_ms", 0),
                    "memory_used_mb": data.get("memory_used_mb", 0),
                    "error": None,
                }
            else:
                return {
                    "model": endpoint["name"],
                    "type": endpoint["type"],
                    "has_tiger": False,
                    "confidence": 0,
                    "prediction": "error",
                    "inference_time_ms": 0,
                    "memory_used_mb": 0,
                    "error": f"HTTP {resp.status_code}",
                }
        except Exception as exc:
            return {
                "model": endpoint["name"],
                "type": endpoint["type"],
                "has_tiger": False,
                "confidence": 0,
                "prediction": "error",
                "inference_time_ms": 0,
                "memory_used_mb": 0,
                "error": str(exc)[:120],
            }

    # Fire all 6 requests concurrently
    async with httpx.AsyncClient() as client:
        tasks = [query_model(client, ep) for ep in MODEL_ENDPOINTS]
        results = await asyncio.gather(*tasks)

    overall_ms = round((time.perf_counter() - overall_start) * 1000, 2)

    return JSONResponse(content={
        "results": results,
        "total_time_ms": overall_ms,
    })
