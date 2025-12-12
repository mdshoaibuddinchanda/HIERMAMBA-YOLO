"""Run a single-image forward pass through the full model.

Usage:
  python scripts/full_model_forward_test.py --model models/hiermamba_yolo11s.yaml [--image path/to/img.jpg]

If --image is omitted, a random 640x640 RGB image is generated.
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks

# Ensure project root on sys.path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Register custom modules so Ultralytics parser can resolve them
from models.modules import IRDCB, MambaNeXt, Mamba
tasks.IRDCB = IRDCB
tasks.MambaNeXt = MambaNeXt
tasks.Mamba = Mamba


def load_image(path: str | None, size: int = 640):
    if path:
        img_path = Path(path)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        return str(img_path)
    # Synthetic uint8 image to avoid dataset dependency
    return torch.randint(0, 256, (size, size, 3), dtype=torch.uint8).numpy()


def main():
    parser = argparse.ArgumentParser(description="Full forward pass sanity check")
    parser.add_argument("--model", default="models/hiermamba_yolo11s.yaml", help="Model YAML or weights path")
    parser.add_argument("--image", default=None, help="Optional image path; if omitted a random image is used")
    parser.add_argument("--size", type=int, default=640, help="Image size for synthetic input")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        model = YOLO(args.model)
    except IndexError as e:
        import traceback
        tb = e.__traceback__
        while tb:
            frame = tb.tb_frame
            if frame.f_code.co_name == "parse_model":
                f_val = frame.f_locals.get("f")
                ch_val = frame.f_locals.get("ch")
                print(f"parse_model failed: f={f_val}, ch_len={len(ch_val) if ch_val is not None else 'n/a'}")
            tb = tb.tb_next
        raise

    img = load_image(args.image, size=args.size)

    with torch.no_grad():
        results = model.predict(img, device=device, verbose=False)

    if not results:
        raise RuntimeError("Model returned no results")

    r = results[0]
    detect = model.model.model[-1]
    strides = getattr(detect, "stride", None)
    head_shapes = [t.shape for t in r.outputs] if hasattr(r, "outputs") else None

    print("Forward pass completed")
    print(f"- Input shape: {r.orig_shape}")
    if strides is not None:
        print(f"- Strides: {strides}")
    print(f"- Boxes detected: {len(r.boxes) if hasattr(r, 'boxes') else 'N/A'}")
    if head_shapes:
        print(f"- Head outputs: {head_shapes}")
    else:
        print("- Head outputs not available in results object")


if __name__ == "__main__":
    main()
