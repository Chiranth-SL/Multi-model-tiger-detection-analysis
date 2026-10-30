/* ================================================================
   Tiger Surveillance Dashboard — Client-Side Logic
   ================================================================
   - Captures camera frames via HTML5 getUserMedia
   - Sends 1 frame/sec to /api/predict-all (all 6 models)
   - Renders results on per-model canvases with overlays
   - Triggers audio beep + visual alerts on detection
   ================================================================ */

// ---------------------------------------------------------------------------
// Model definitions (must match backend MODEL_ENDPOINTS order)
// ---------------------------------------------------------------------------
const MODELS = [
    { id: "yolov8",       name: "YOLOv8 Nano",     type: "Detector" },
    { id: "megadetector",  name: "MegaDetector v5",  type: "Wildlife Detector" },
    { id: "resnet18",      name: "ResNet-18",        type: "Classifier" },
    { id: "googlenet",     name: "GoogLeNet",        type: "Classifier" },
    { id: "vgg11",         name: "VGG-11",           type: "Classifier" },
    { id: "speciesnet",    name: "SpeciesNet",        type: "Species Classifier" },
];

// ---------------------------------------------------------------------------
// State & 5-Minute Alert Latch
// ---------------------------------------------------------------------------
const LATCH_DURATION_MS = 5 * 60 * 1000; // 5 minutes
const lastDetectionTime = {};            // Tracks last tiger detection timestamp per model
const lastDetectionConf = {};            // Tracks peak confidence during latch

let stream = null;           // MediaStream from camera
let isMuted = false;
let audioCtx = null;
let isStreaming = false;

// Grab DOM handles
const hiddenVideo    = document.getElementById("hiddenVideo");
const cameraSelect   = document.getElementById("cameraSelect");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdDisplay = document.getElementById("thresholdDisplay");
const btnStart       = document.getElementById("btnStart");
const btnStop        = document.getElementById("btnStop");
const btnMute        = document.getElementById("btnMute");
const alertBanner    = document.getElementById("alertBanner");
const modelGrid      = document.getElementById("modelGrid");
const logContainer   = document.getElementById("logContainer");
const clockDisplay   = document.getElementById("clockDisplay");

// ---------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
    buildModelCards();
    enumerateCameras();
    updateClock();
    setInterval(updateClock, 1000);

    thresholdSlider.addEventListener("input", () => {
        thresholdDisplay.textContent = thresholdSlider.value + "%";
    });
});

function updateClock() {
    const now = new Date();
    clockDisplay.textContent = now.toLocaleTimeString();
}

// ---------------------------------------------------------------------------
// Camera enumeration
// ---------------------------------------------------------------------------
async function enumerateCameras() {
    try {
        // Request a temporary stream to trigger browser permission prompt
        const tempStream = await navigator.mediaDevices.getUserMedia({ video: true });
        tempStream.getTracks().forEach(t => t.stop());

        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === "videoinput");

        cameraSelect.innerHTML = "";
        if (videoDevices.length === 0) {
            cameraSelect.innerHTML = '<option value="">No cameras found</option>';
            return;
        }

        videoDevices.forEach((device, i) => {
            const opt = document.createElement("option");
            opt.value = device.deviceId;
            opt.textContent = device.label || ("Camera " + (i + 1));
            cameraSelect.appendChild(opt);
        });
    } catch (err) {
        cameraSelect.innerHTML = '<option value="">Camera access denied</option>';
        addLog("error", "Camera access denied: " + err.message);
    }
}

// ---------------------------------------------------------------------------
// Build the 6 model cards in the grid
// ---------------------------------------------------------------------------
function buildModelCards() {
    modelGrid.innerHTML = "";
    MODELS.forEach((m) => {
        const card = document.createElement("div");
        card.className = "model-card idle";
        card.id = "card-" + m.id;
        card.innerHTML = `
            <div class="card-header">
                <div>
                    <div class="model-name">${m.name}</div>
                    <div class="model-type">${m.type}</div>
                </div>
                <span class="status-badge waiting" id="badge-${m.id}">WAITING</span>
            </div>
            <div class="card-video">
                <canvas id="canvas-${m.id}" width="640" height="400"></canvas>
                <div class="overlay-text" id="time-${m.id}">-- ms</div>
                <div class="confidence-overlay low" id="conf-${m.id}" style="display:none;">0%</div>
            </div>
            <div class="card-stats">
                <div>Inference: <span class="stat-value" id="stat-time-${m.id}">--</span> ms</div>
                <div>Memory: <span class="stat-value" id="stat-mem-${m.id}">--</span> MB</div>
                <div>Confidence: <span class="stat-value" id="stat-conf-${m.id}">--</span>%</div>
            </div>
        `;
        modelGrid.appendChild(card);
    });
}

// ---------------------------------------------------------------------------
// Start / Stop streaming
// ---------------------------------------------------------------------------
async function startStream() {
    const deviceId = cameraSelect.value;
    if (!deviceId) {
        addLog("error", "No camera selected.");
        return;
    }

    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { deviceId: { exact: deviceId }, width: 640, height: 480 }
        });
        hiddenVideo.srcObject = stream;
        await hiddenVideo.play();
    } catch (err) {
        addLog("error", "Failed to open camera: " + err.message);
        return;
    }

    isStreaming = true;
    btnStart.style.display = "none";
    btnStop.style.display = "flex";
    cameraSelect.disabled = true;
    addLog("info", "Live stream started. Capturing at 1 FPS.");

    // Draw initial frame on all canvases
    drawFrameToAllCanvases();

    // Start adaptive self-regulating inference loop (never stacks requests)
    runInferenceLoop();
}

async function runInferenceLoop() {
    while (isStreaming) {
        const start = performance.now();
        await captureAndInfer();
        const elapsed = performance.now() - start;
        const sleepMs = Math.max(100, 1000 - elapsed);
        await new Promise(resolve => setTimeout(resolve, sleepMs));
    }
}

function stopStream() {
    isStreaming = false;
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    hiddenVideo.srcObject = null;

    // Reset detection latches
    for (let k in lastDetectionTime) delete lastDetectionTime[k];
    for (let k in lastDetectionConf) delete lastDetectionConf[k];

    btnStart.style.display = "flex";
    btnStop.style.display = "none";
    cameraSelect.disabled = false;

    // Reset all cards to idle
    MODELS.forEach((m) => {
        const card = document.getElementById("card-" + m.id);
        card.className = "model-card idle";
        const badge = document.getElementById("badge-" + m.id);
        badge.className = "status-badge waiting";
        badge.textContent = "STOPPED";
        const conf = document.getElementById("conf-" + m.id);
        conf.style.display = "none";
    });

    alertBanner.className = "alert-banner safe";
    alertBanner.textContent = "✅ STATUS: STREAM STOPPED";

    addLog("info", "Live stream stopped.");
}

// ---------------------------------------------------------------------------
// Draw the current camera frame onto all 6 canvases
// ---------------------------------------------------------------------------
function drawFrameToAllCanvases() {
    if (!isStreaming) return;
    MODELS.forEach((m) => {
        const canvas = document.getElementById("canvas-" + m.id);
        const ctx = canvas.getContext("2d");
        ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
    });
    requestAnimationFrame(drawFrameToAllCanvases);
}

// ---------------------------------------------------------------------------
// Capture one frame + send to backend
// ---------------------------------------------------------------------------
async function captureAndInfer() {
    if (!isStreaming) return;

    // Capture frame from hidden video to an off-screen canvas
    const captureCanvas = document.createElement("canvas");
    captureCanvas.width = 640;
    captureCanvas.height = 480;
    const ctx = captureCanvas.getContext("2d");
    ctx.drawImage(hiddenVideo, 0, 0, 640, 480);

    // Convert to JPEG blob
    const blob = await new Promise(resolve => captureCanvas.toBlob(resolve, "image/jpeg", 0.85));

    // Send to backend
    const formData = new FormData();
    formData.append("file", blob, "frame.jpg");

    try {
        const response = await fetch("/api/predict-all", {
            method: "POST",
            body: formData,
        });

        if (response.status === 401) {
            stopStream();
            addLog("error", "Authentication failed. Please reload the page.");
            return;
        }

        const data = await response.json();
        processResults(data);
    } catch (err) {
        addLog("error", "Inference request failed: " + err.message);
    }
}

// ---------------------------------------------------------------------------
// Process results from all 6 models
// ---------------------------------------------------------------------------
function processResults(data) {
    const threshold = parseInt(thresholdSlider.value);
    const results = data.results || [];
    let tigerDetectedModels = [];
    let newlyDetectedModels = [];
    const now = Date.now();

    results.forEach((result, index) => {
        if (index >= MODELS.length) return;
        const m = MODELS[index];

        const card = document.getElementById("card-" + m.id);
        const badge = document.getElementById("badge-" + m.id);
        const confOverlay = document.getElementById("conf-" + m.id);
        const timeOverlay = document.getElementById("time-" + m.id);
        const statTime = document.getElementById("stat-time-" + m.id);
        const statMem = document.getElementById("stat-mem-" + m.id);
        const statConf = document.getElementById("stat-conf-" + m.id);

        const confidence = result.confidence || 0;
        const hasTigerLive = result.has_tiger && confidence >= threshold;
        const hasError = result.error !== null;

        // All 6 models stay latched in the alert state for 5 minutes after a detection.
        const canLatch = true;

        if (hasTigerLive) {
            // New or ongoing detection: record timestamp & peak confidence
            if (!lastDetectionTime[m.id]) {
                newlyDetectedModels.push(m.name);
            }
            lastDetectionTime[m.id] = now;
            lastDetectionConf[m.id] = Math.max(lastDetectionConf[m.id] || 0, confidence);
        }

        // Determine if model is in alert state (live or latched within 5 minutes)
        const timeSince = lastDetectionTime[m.id] ? (now - lastDetectionTime[m.id]) : Infinity;
        const isLatched = (timeSince < LATCH_DURATION_MS);
        const isTigerAlert = hasTigerLive || isLatched;

        // Update card visual state
        if (hasError) {
            card.className = "model-card idle";
            badge.className = "status-badge error";
            badge.textContent = "ERROR";
            confOverlay.style.display = "none";
        } else if (isTigerAlert) {
            card.className = "model-card tiger-detected";
            badge.className = "status-badge detected";

            if (hasTigerLive) {
                badge.textContent = "🚨 TIGER LIVE";
            } else {
                const remainingSec = Math.max(0, Math.ceil((LATCH_DURATION_MS - timeSince) / 1000));
                const min = Math.floor(remainingSec / 60);
                const sec = remainingSec % 60;
                badge.textContent = `🚨 TIGER (${min}m ${sec < 10 ? '0' : ''}${sec}s)`;
            }

            confOverlay.style.display = "block";
            confOverlay.className = "confidence-overlay high";
            const displayConf = hasTigerLive ? confidence : (lastDetectionConf[m.id] || confidence);
            confOverlay.textContent = displayConf.toFixed(1) + "%";

            tigerDetectedModels.push(m.name + (hasTigerLive ? "" : " [latched]"));
        } else {
            // Latch expired or normal clear
            delete lastDetectionTime[m.id];
            delete lastDetectionConf[m.id];

            card.className = "model-card clear";
            badge.className = "status-badge clear";
            badge.textContent = "✅ CLEAR";
            confOverlay.style.display = "block";
            confOverlay.className = "confidence-overlay low";
            confOverlay.textContent = confidence.toFixed(1) + "%";
        }

        // Update stats
        timeOverlay.textContent = (result.inference_time_ms || 0) + " ms";
        statTime.textContent = result.inference_time_ms || "--";
        statMem.textContent = result.memory_used_mb || "--";
        statConf.textContent = confidence.toFixed(1);
    });

    // Update the master alert banner
    if (tigerDetectedModels.length > 0) {
        alertBanner.className = "alert-banner danger";
        alertBanner.textContent =
            "🚨 ALERT: Tiger detected by " +
            tigerDetectedModels.length + "/6 models — " +
            tigerDetectedModels.join(", ");

        // Play audio alert only when a live detection happens on camera
        if (newlyDetectedModels.length > 0) {
            if (!isMuted) playBeep();
            addLog("alert", "Tiger detected by: " + newlyDetectedModels.join(", "));
        }
    } else {
        alertBanner.className = "alert-banner safe";
        alertBanner.textContent = "✅ STATUS: ALL CLEAR — No Tiger Detected";
    }
}

// ---------------------------------------------------------------------------
// Audio beep using Web Audio API
// ---------------------------------------------------------------------------
function playBeep() {
    try {
        if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        // Play two short beeps
        [0, 0.15].forEach(delay => {
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.type = "square";
            osc.frequency.value = 880;
            gain.gain.value = 0.15;
            osc.start(audioCtx.currentTime + delay);
            osc.stop(audioCtx.currentTime + delay + 0.1);
        });
    } catch (e) {
        // Audio not supported; silently ignore
    }
}

function toggleMute() {
    isMuted = !isMuted;
    btnMute.textContent = isMuted ? "🔇 Sound OFF" : "🔊 Sound ON";
    btnMute.classList.toggle("active", isMuted);
    addLog("info", isMuted ? "Audio alerts muted." : "Audio alerts enabled.");
}

// ---------------------------------------------------------------------------
// Activity log
// ---------------------------------------------------------------------------
function addLog(type, message) {
    const now = new Date().toLocaleTimeString();
    const cls = type === "alert" ? "log-alert" : type === "error" ? "log-alert" : "log-info";
    const entry = document.createElement("div");
    entry.className = cls;
    entry.textContent = "[" + now + "] " + message;
    logContainer.appendChild(entry);
    logContainer.scrollTop = logContainer.scrollHeight;

    // Keep max 100 entries
    while (logContainer.children.length > 100) {
        logContainer.removeChild(logContainer.firstChild);
    }
}
