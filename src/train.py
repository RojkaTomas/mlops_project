# src/train.py
import argparse, json, shutil
from pathlib import Path

MODEL_FILES = ["deploy.prototxt", "res10_300x300_ssd_iter_140000_fp16.caffemodel"]

def safe_copy(src: Path, dst: Path):
    src = src.resolve()
    dst = dst.resolve()
    if src == dst:
        return
    shutil.copyfile(src, dst)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_model_dir", required=True)
    ap.add_argument("--model_artifact_dir", required=True)
    ap.add_argument("--conf_thresh", type=float, default=0.5)
    args = ap.parse_args()

    in_dir = Path(args.input_model_dir)
    out_dir = Path(args.model_artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # copy model files
    for fname in MODEL_FILES:
        safe_copy(in_dir / fname, out_dir / fname)

    # write metadata
    meta = {
        "backend": "opencv-dnn",
        "input_size": 300,
        "conf_thresh": args.conf_thresh,
        "files": MODEL_FILES,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print("Saved model artifact to:", out_dir)

if __name__ == "__main__":
    main()
