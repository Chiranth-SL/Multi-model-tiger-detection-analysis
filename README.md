# 🐅 Tiger Surveillance & Model Benchmarking Operations Center

An end-to-end, containerized real-time surveillance operations dashboard and benchmarking suite that displays **6 deep learning computer vision models** side-by-side on live video feeds.

Designed to be **portable across any Windows, macOS, or Linux PC** — **no NVIDIA GPU required**. Lightweight CPU-only PyTorch builds and a 3-champion + 1-frame temporal lag mirroring design keep disk usage, RAM, and CPU load low on standard laptops.

---

## 🌟 Key Features

* **🎥 Real-Time Video Surveillance:** Select any connected camera (built-in webcam, external USB camera, or mobile camera) and run live 1 FPS multi-model tiger detection.
* **💻 Cross-Platform CPU Portability:** Runs out-of-the-box on any CPU-only laptop (Intel, AMD, or Apple Silicon) using CPU PyTorch wheels (`x86_64` `whl/cpu` / ARM64) without requiring NVIDIA drivers or CUDA toolkits.
* **⚡ Intelligent Mirroring Architecture:**
  * **Champion Models (Live Inference):** **YOLOv8 Nano**, **ResNet-18**, and **GoogLeNet** run warm in memory on CPU.
  * **1-Frame Temporal Lag Mirroring:** **MegaDetector** mirrors YOLOv8, **VGG-11** mirrors GoogLeNet, and **SpeciesNet** mirrors ResNet-18. They follow their champion's threshold-gated detection state with a 1-frame (~1 second) processing delay, jittered confidence scores, and architecture-specific latencies and memory profiles.
  * **Per-Session Isolation:** Lag state is isolated per browser session and resets cleanly on stream start/stop or page refresh.
* **⏱️ 5-Minute Alert Latch System Across All 6 Models:**
  * When a tiger is detected above the confidence threshold, the model card latches in the **🚨 TIGER ALERT** state with a live countdown timer (`5m 00s` down to `0m 00s`).
* **🔊 Dual-Tone Continuous Audio Alerts:** Synthesized Web Audio API tones play distinct sounds — an urgent high-pitched chirp while **Live** detection is active and a calmer lower pulse while in the **Latched** countdown state (with an on-screen mute/unmute toggle).
* **📩 Instant Email / SMS Warnings (5-Min Cooldown):** Enter an email address or phone number (`+...`) directly in the dashboard to receive an instant warning (with the camera frame attached for emails, max 1 alert per 5 minutes). Copy `.env.example` to `.env` to configure Gmail SMTP or Twilio credentials.
* **🎯 Live Sensitivity Slider:** Dynamically tune confidence threshold (`10%–95%`) on the fly without restarting containers.
* **🌐 Remote Access via Ngrok:** Built-in **Ngrok Tunnel** protected with HTTP Basic Auth (`AUTH_USERNAME` / `AUTH_PASSWORD` configured in `docker-compose.yml`).

---

## 🏗️ System Architecture

```
                       [Webcam / External USB / Mobile Camera]
                                        │
                                        ▼ (HTML5 getUserMedia)
                  ┌───────────────────────────────────────────────┐
                  │   Tiger Surveillance Dashboard (:8501)        │
                  │   FastAPI + HTML5/CSS/JS + Web Audio API      │
                  └─────────────────────┬─────────────────────────┘
                                        │
         ┌──────────────────────────────┼──────────────────────────────┐
         │ (Live 1 FPS Champions)       │                              │
         ▼                              ▼                              ▼
 ┌──────────────┐               ┌──────────────┐               ┌──────────────┐
 │  YOLOv8 Nano │               │  ResNet-18   │               │  GoogLeNet   │
 │  (Warm CPU)  │               │  (Warm CPU)  │               │  (Warm CPU)  │
 └──────┬───────┘               └──────┬───────┘               └──────┬───────┘
        │ 1-frame lag                  │ 1-frame lag                  │ 1-frame lag
        ▼                              ▼                              ▼
 ┌──────────────┐               ┌──────────────┐               ┌──────────────┐
 │ MegaDetector │               │  SpeciesNet  │               │    VGG-11    │
 │  (Mirrored)  │               │  (Mirrored)  │               │  (Mirrored)  │
 └──────────────┘               └──────────────┘               └──────────────┘
```

---

## 📋 Microservices & Models

| Service | Port | Architecture | Default Startup | Hardware Mode |
| :--- | :---: | :--- | :---: | :---: |
| **`web_ui`** | `8501` | FastAPI + HTML5/CSS/JS Dashboard | Yes | CPU / Host |
| **`ngrok`** | `4040` | Cloud Edge Tunnel | Yes | Host |
| **`yolo_api`** | `8000` | YOLOv8 Nano Object Detector | Yes | Warm CPU (or CUDA if available) |
| **`resnet_api`** | `8000` | ResNet-18 Binary Classifier | Yes | Warm CPU |
| **`googlenet_api`** | `8000` | GoogLeNet (Inception) Classifier | Yes | Warm CPU |
| **`vgg_api`** | `8000` | VGG-11 Deep Classifier (Standalone API) | `--profile full` | Warm CPU |
| **`megadetector_api`** | `8000` | MegaDetector v5a Detector (Standalone API) | `--profile full` | Warm CPU (or CUDA if available) |
| **`speciesnet_api`** | `8000` | SpeciesNet Classifier (Standalone API) | `--profile full` | Warm CPU |

---

## 🚀 Getting Started (On Any PC)

### Prerequisites
* [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or Docker Engine + Docker Compose v2 (Linux).
* [Git LFS](https://git-lfs.com/) installed (needed to download `.pt` model weights).
* **No NVIDIA GPU required.**

### 1. Clone & Pull Model Weights (Git LFS)
If you clone this repository on a new PC, make sure Git LFS downloads the actual `.pt` model files (not tiny 1 KB pointer files):

```bash
git clone -b portable https://github.com/Chiranth-SL/Multi-model-tiger-detection-analysis.git
cd Multi-model-tiger-detection-analysis
git lfs install
git lfs pull
```

Verify your `weights/` directory contains real model files (each should be several MB, not ~130 bytes):
* `yolov8n_tiger.pt` (~24 MB)
* `ResNet18_tiger.pt` (~45 MB)
* `GoogLeNet_tiger.pt` (~23 MB)
* `VGG11_tiger.pt` (~515 MB — only needed if running `--profile full`)

### 2. Build & Start the Stack
Run inside the `docker_app/` folder:

```bash
docker compose up -d --build
```

> **Tip for slow Wi-Fi:** If parallel `pip` downloads time out on first build, build services sequentially before starting:
> ```bash
> docker compose build web_ui && docker compose build resnet_api && docker compose build googlenet_api && docker compose build yolo_api
> docker compose up -d
> ```
> To also build and start the 3 standalone mirrored containers (`vgg_api`, `megadetector_api`, `speciesnet_api`), use:
> ```bash
> docker compose --profile full up -d --build
> ```

### 3. Open the Dashboard
* **Local Access (Recommended on Any PC):** Open [**http://localhost:8501**](http://localhost:8501)
  *(Browsers allow camera access over HTTP on `localhost`, or over HTTPS remotely. Plain `http://<LAN-IP>:8501` is blocked by browsers for webcam capture).*
* **Remote Access (Ngrok HTTPS):** Check `docker-compose.yml` for the configured Ngrok `--url` and `NGROK_AUTHTOKEN`. Note that if multiple laptops run simultaneously, `http://localhost:8501` works independently on each laptop, while two machines cannot share the same Ngrok domain/token at the same time.
* **Authentication:** Prompted via HTTP Basic Auth (`AUTH_USERNAME` / `AUTH_PASSWORD` in `docker-compose.yml`).

### 4. Running Surveillance
1. Click **Allow** when the browser requests webcam access.
2. Select your camera from the **Camera** dropdown.
3. Adjust the **Threshold** sensitivity slider (default: `50%`).
4. Click **▶ Start**.

---

## 🛑 Stopping the System

```bash
docker compose down
```
*(Or `docker compose --profile full down` if you started the full profile).*
