import argparse
import time
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils import list_images


def pil_to_bgr(pil: Image.Image) -> np.ndarray:
    rgb = np.array(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--max_images", type=int, default=200)
    ap.add_argument("--eval_out", type=str, required=True)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    proto = model_dir / "deploy.prototxt"
    weights = model_dir / "res10_300x300_ssd_iter_140000_fp16.caffemodel"

    if not proto.exists() or not weights.exists():
        raise FileNotFoundError("Model files missing")

    net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))

    conf_thresh = 0.5
    meta = model_dir / "meta.json"
    if meta.exists():
        conf_thresh = float(json.loads(meta.read_text())["conf_thresh"])

    images = list_images(args.images_dir)[: args.max_images]
    if not images:
        raise RuntimeError("No images found for evaluation")

    has_face = 0
    total_faces = 0
    latencies = []

    for img_path in images:
        pil = Image.open(img_path).convert("RGB")
        bgr = pil_to_bgr(pil)
        h, w = bgr.shape[:2]

        blob = cv2.dnn.blobFromImage(
            cv2.resize(bgr, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )

        net.setInput(blob)

        t0 = time.time()
        detections = net.forward()
        latencies.append((time.time() - t0) * 1000)

        faces = 0
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf >= conf_thresh:
                faces += 1

        if faces > 0:
            has_face += 1
        total_faces += faces

    n = len(images)

    metrics = {
        "num_images": n,
        "images_with_face": has_face,
        "images_with_face_pct": has_face / n,
        "total_faces": total_faces,
        "avg_faces_per_image": total_faces / n,
        "avg_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "conf_thresh": conf_thresh,
    }

    # WRITE OUTPUT ARTIFACT
    out_dir = Path(args.eval_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("=== EVALUATION METRICS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
