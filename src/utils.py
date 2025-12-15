import os
import json
import pickle
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
from PIL import Image

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def read_image(path: str | Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img

def save_pickle(obj, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path: str | Path):
    with open(path, "rb") as f:
        return pickle.load(f)

def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    # a,b: (d,)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)

def top1_match(embedding: np.ndarray, centroids: Dict[str, np.ndarray]) -> Tuple[str, float]:
    best_label = "unknown"
    best_score = -1.0
    for label, c in centroids.items():
        s = cosine_sim(embedding, c)
        if s > best_score:
            best_score = s
            best_label = label
    return best_label, best_score

def list_images(root: str | Path) -> List[Path]:
    root = Path(root)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".pgm"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]

