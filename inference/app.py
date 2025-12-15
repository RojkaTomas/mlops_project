import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image

app = FastAPI(title="SecurePass Face Detection API", version="1.0.0")


def pick_model_dir() -> Path:
    # 1) explicit override (best for k8s)
    env_dir = os.getenv("MODEL_DIR")
    if env_dir:
        return Path(env_dir)

    # 2) AzureML mounted models (typical)
    #    /var/azureml-app/azureml-models/<model-name>/<version>/
    azure_base = Path("/var/azureml-app/azureml-models")
    if azure_base.exists():
        model_name = os.getenv("AZUREML_MODEL_NAME", "face-detector")
        model_ver = os.getenv("AZUREML_MODEL_VERSION", "1")
        candidate = azure_base / model_name / model_ver
        if candidate.exists():
            return candidate

        # fallback: first available model/version
        models = sorted([p for p in azure_base.iterdir() if p.is_dir()])
        if models:
            versions = sorted([p for p in models[0].iterdir() if p.is_dir()])
            if versions:
                return versions[0]

    # 3) Local image path used in Docker/Kubernetes for this project
    return Path("/app/model")


class State:
    net: Optional[cv2.dnn_Net] = None
    conf_thresh: float = 0.5
    ready: bool = False
    error: Optional[str] = None
    model_dir: Path = Path("/app/model")


state = State()


def pil_to_bgr(pil: Image.Image) -> np.ndarray:
    rgb = np.array(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@app.on_event("startup")
def startup():
    state.model_dir = pick_model_dir()
    proto = state.model_dir / "deploy.prototxt"
    weights = state.model_dir / "res10_300x300_ssd_iter_140000_fp16.caffemodel"
    meta = state.model_dir / "meta.json"

    if meta.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            state.conf_thresh = float(m.get("conf_thresh", state.conf_thresh))
        except Exception:
            pass

    if not proto.exists() or not weights.exists():
        state.ready = False
        state.error = (
            f"Model not ready. Missing files in {state.model_dir}. "
            f"Expected: {proto.name} and {weights.name}"
        )
        return

    try:
        state.net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        state.ready = True
        state.error = None
    except Exception as e:
        state.ready = False
        state.error = f"Failed to load model: {repr(e)}"


@app.get("/health")
def health():
    return {"status": "ok" if state.ready else "not_ready", "ready": state.ready, "error": state.error}


@app.get("/version")
def version():
    return {
        "service_version": app.version,
        "detector": "OpenCV DNN ResNet SSD (Caffe)",
        "conf_thresh": state.conf_thresh,
        "input_size": [300, 300],
        "model_dir": str(state.model_dir),
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not state.ready or state.net is None:
        raise HTTPException(status_code=503, detail=(state.error or "Model not ready."))

    t0 = time.time()
    data = await file.read()

    try:
        pil = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    bgr = pil_to_bgr(pil)
    h, w = bgr.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(bgr, (300, 300)),
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
    )

    state.net.setInput(blob)
    detections = state.net.forward()  # (1, 1, N, 7)

    faces: List[Dict[str, Any]] = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < state.conf_thresh:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype("float").tolist()

        x1 = max(0.0, min(x1, w - 1.0))
        y1 = max(0.0, min(y1, h - 1.0))
        x2 = max(0.0, min(x2, w - 1.0))
        y2 = max(0.0, min(y2, h - 1.0))

        faces.append({"bbox": [x1, y1, x2, y2], "score": conf})

    ms = int((time.time() - t0) * 1000)
    return {"num_faces": len(faces), "faces": faces, "latency_ms": ms}
