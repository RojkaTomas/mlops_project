import argparse
from pathlib import Path

from utils import load_pickle, load_json, read_image, cosine_sim
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, default="inference/model")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    artifact = load_pickle(Path(args.model_dir) / "index.pkl")
    meta = load_json(Path(args.model_dir) / "meta.json")
    centroids = artifact["centroids"]
    threshold = float(meta["threshold_cosine"])

    device = args.device
    mtcnn = MTCNN(image_size=160, margin=20, device=device)
    embedder = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    img = read_image(args.image)
    face = mtcnn(img)
    if face is None:
        print("No face detected.")
        return
    face = face.unsqueeze(0).to(device)
    with torch.no_grad():
        emb = embedder(face).cpu().numpy()[0]
    emb = emb / (np.linalg.norm(emb) + 1e-9)

    best_label = None
    best_score = -1
    for label, c in centroids.items():
        s = cosine_sim(emb, c)
        if s > best_score:
            best_score = s
            best_label = label

    pred = best_label if best_score >= threshold else "unknown"
    print({"pred": pred, "score": float(best_score), "threshold": threshold})

if __name__ == "__main__":
    main()
