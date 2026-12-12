import os
import json
import math
import time
import asyncio

import numpy as np
from scipy.signal import resample_poly

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neural import load_neural_models

# ============================================================
# CONFIGURATION
# ============================================================
# Semua folder relatif terhadap file ini, bukan working directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_dir(*names):
    """
    Folder pertama yang ada dari beberapa nama.
    Linux membedakan huruf besar/kecil, Windows tidak, jadi dicek berurutan.
    """
    for name in names:
        path = os.path.join(BASE_DIR, name)
        if os.path.isdir(path):
            return path
    return os.path.join(BASE_DIR, names[0])


STATIC_DIR = find_dir("static")
MUSIC_DIR = find_dir("music", "Music")
MODELS_DIR = os.environ.get("MODELS_DIR") or find_dir("Models", "models")

# Audio & Sliding Window (1.5 detik, geser tiap 125 ms)
TARGET_SR = 16000
DURATION = 1.5
WINDOW_SIZE = int(TARGET_SR * DURATION)   # 24.000 sampel (1.5 detik)
HOP_SIZE = 2000                           # 125 ms (diperkecil dari 250 ms)
COMMAND_COOLDOWN = 1.0                    # Cooldown 1.0 detik setelah trigger

# Normalisasi aman (RMS Gate + Gain Cap) agar noise pelan tidak dikuatkan
RMS_GATE = 0.01
MAX_GAIN = 8.0

# Per-class threshold (Play lebih ketat untuk mencegah false trigger)
CLASS_THRESHOLDS = {
    "Play": 0.80,
    "Pause": 0.65,
    "Next_track": 0.65,
    "Previous_track": 0.65,
}
DEFAULT_THRESHOLD = 0.65

# Temporal smoothing: wajib 2 jendela berturut-turut di atas threshold
REQUIRED_CONSECUTIVE = 2


# ============================================================
# AUDIO PREPROCESSING
# ============================================================
def resample_audio(audio: np.ndarray, original_sr: int) -> np.ndarray:
    """Resample audio ke TARGET_SR (16 kHz) menggunakan scipy resample_poly."""
    if not original_sr or int(original_sr) == TARGET_SR:
        return np.asarray(audio, dtype=np.float32)

    gcd = math.gcd(int(original_sr), TARGET_SR)
    up = TARGET_SR // gcd
    down = int(original_sr) // gcd
    return resample_poly(audio, up, down).astype(np.float32)


def preprocess_audio(audio: np.ndarray) -> np.ndarray:
    """
    Preprocess jendela audio sebelum inferensi:
    - RMS Gate & Gain Cap (mencegah suara latar pelan ikut dikuatkan)
    - Durasi tetap 1.5 detik (24.000 sampel), zero-padding jika lebih pendek
    """
    audio = np.asarray(audio, dtype=np.float32)

    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-10))
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0

    if rms >= RMS_GATE and peak > 0.0:
        gain = min(1.0 / peak, MAX_GAIN)
        audio = audio * gain

    if len(audio) < WINDOW_SIZE:
        audio = np.pad(audio, (0, WINDOW_SIZE - len(audio)), mode="constant")
    elif len(audio) > WINDOW_SIZE:
        audio = audio[-WINDOW_SIZE:]

    return audio.astype(np.float32)


# ============================================================
# TEMPORAL SMOOTHING + PER-CLASS THRESHOLD
# ============================================================
class CommandSmoother:
    """
    Mewajibkan N jendela berturut-turut memprediksi kelas perintah yang sama
    di atas per-class threshold sebelum mengeksekusi perintah, lalu cooldown.
    """

    def __init__(self, required_consecutive: int = REQUIRED_CONSECUTIVE, cooldown: float = COMMAND_COOLDOWN):
        self.required_consecutive = required_consecutive
        self.cooldown = cooldown
        self.last_cmd = None
        self.streak = 0
        self.last_trigger_time = 0.0

    def reset(self):
        self.last_cmd = None
        self.streak = 0

    def update(self, command: str, confidence: float, thresholds: dict | None = None) -> str | None:
        now = time.monotonic()

        # Abaikan selama cooldown atau jika kelas Unknown
        if command == "Unknown" or (now - self.last_trigger_time) < self.cooldown:
            self.reset()
            return None

        active_thresholds = thresholds or CLASS_THRESHOLDS
        threshold = float(active_thresholds.get(command, DEFAULT_THRESHOLD))

        if confidence >= threshold:
            if command == self.last_cmd:
                self.streak += 1
            else:
                self.last_cmd = command
                self.streak = 1

            if self.streak >= self.required_consecutive:
                self.last_trigger_time = now
                self.reset()
                return command
        else:
            self.reset()

        return None


# ============================================================
# LOAD MODELS (ONNX Runtime via neural.py)
# ============================================================
MODELS = load_neural_models(MODELS_DIR)

if MODELS:
    print(
        "Models loaded:",
        ", ".join(m.display_name for m in MODELS.values()),
    )

    # Warm-up sekali saat startup agar inferensi pertama cepat
    warmup_audio = np.random.default_rng(0).uniform(
        -0.1, 0.1, WINDOW_SIZE
    ).astype(np.float32)

    for recognizer in MODELS.values():
        recognizer.predict_proba(warmup_audio)
else:
    print(
        f"Warning: no models found in '{MODELS_DIR}'. "
        "Export .onnx and .json files from the training notebook and copy them there."
    )

DEFAULT_MODEL = next(iter(MODELS), None)


# ============================================================
# FASTAPI APP
# ============================================================
app = FastAPI(title="Real-Time Speech Command Recognition")

# Static frontend
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
else:
    print(f"Warning: static folder not found: {STATIC_DIR}")

# Music files (tidak crash bila folder musik tidak ada)
if os.path.isdir(MUSIC_DIR):
    app.mount("/music", StaticFiles(directory=MUSIC_DIR), name="music")
else:
    print(f"Warning: music folder not found: {MUSIC_DIR}")


# ============================================================
# ROOT PAGE
# ============================================================
@app.get("/")
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ============================================================
# SONG API
# ============================================================
@app.get("/api/songs")
async def get_songs():
    if not os.path.exists(MUSIC_DIR):
        return []

    supported_extensions = (".mp3", ".wav", ".ogg", ".m4a")
    songs = []

    for filename in os.listdir(MUSIC_DIR):
        if filename.lower().endswith(supported_extensions):
            songs.append(
                {
                    "name": os.path.splitext(filename)[0],
                    "filename": filename,
                    "url": "/music/" + filename,
                }
            )

    songs.sort(key=lambda x: x["name"].lower())
    return songs


# ============================================================
# MODEL API
# ============================================================
@app.get("/api/models")
async def get_models():
    return [
        {
            "key": key,
            "name": recognizer.display_name,
        }
        for key, recognizer in MODELS.items()
    ]


# ============================================================
# REAL-TIME WEBSOCKET INFERENCE
# ============================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    if not MODELS or DEFAULT_MODEL is None:
        await websocket.send_json({"error": "No models loaded on server."})
        await websocket.close()
        return

    active_model_key = DEFAULT_MODEL
    client_sr = TARGET_SR
    audio_buffer = np.zeros(WINDOW_SIZE, dtype=np.float32)
    samples_since_hop = 0
    smoother = CommandSmoother()

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            # Pesan teks JSON (konfigurasi sample_rate / ganti model)
            if message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                if "sample_rate" in data and data["sample_rate"]:
                    client_sr = int(data["sample_rate"])

                requested_model = data.get("model")
                if requested_model and requested_model in MODELS:
                    active_model_key = requested_model
                    smoother.reset()
                    await websocket.send_json(
                        {
                            "type": "model_changed",
                            "model": active_model_key,
                            "name": MODELS[active_model_key].display_name,
                        }
                    )
                continue

            # Pesan biner Float32Array audio dari browser AudioWorklet
            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            chunk = np.frombuffer(raw_bytes, dtype=np.float32)
            if chunk.size == 0:
                continue

            if client_sr != TARGET_SR:
                chunk = resample_audio(chunk, client_sr)

            # Geser rolling buffer 1.5 detik
            n = len(chunk)
            if n >= WINDOW_SIZE:
                audio_buffer = chunk[-WINDOW_SIZE:].copy()
            else:
                audio_buffer = np.roll(audio_buffer, -n)
                audio_buffer[-n:] = chunk

            samples_since_hop += n

            # Jalankan inferensi setiap HOP_SIZE (125 ms)
            if samples_since_hop < HOP_SIZE:
                continue
            samples_since_hop = 0

            window = preprocess_audio(audio_buffer)
            recognizer = MODELS[active_model_key]

            probs = await asyncio.to_thread(recognizer.predict_proba, window)
            probs = np.asarray(probs, dtype=np.float32)

            best_idx = int(np.argmax(probs))
            best_cmd = recognizer.class_names[best_idx]
            best_conf = float(probs[best_idx])

            # Gunakan per-class threshold dari metadata model jika ada, fallback ke CLASS_THRESHOLDS
            model_thresholds = getattr(recognizer, "per_class_thresholds", None) or CLASS_THRESHOLDS
            triggered_cmd = smoother.update(best_cmd, best_conf, thresholds=model_thresholds)

            if triggered_cmd is not None:
                await websocket.send_json(
                    {
                        "command": triggered_cmd,
                        "confidence": round(best_conf, 4),
                        "model": active_model_key,
                        "probabilities": {
                            name: round(float(p), 4)
                            for name, p in zip(recognizer.class_names, probs)
                        },
                    }
                )

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket error: {e}")
