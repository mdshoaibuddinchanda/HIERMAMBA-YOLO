# scripts/profile.py
from typing import Any
from ultralytics import YOLO  # type: ignore[attr-defined]
from ptflops import get_model_complexity_info
import torch
import argparse
import os
import time


def profile_model(model_path, imgsz=640, device="auto", iters=100, warmup=10, batch=1):
    """Profile model FLOPs, parameters, and inference speed."""
    print(f"Profiling model: {model_path}")
    print(f"Input size: {imgsz}x{imgsz}")
    print(f"Batch size: {batch}")

    device = device.lower()
    if device == "cpu":
        device = "cpu"
    elif device == "cuda" and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = YOLO(model_path)
    model_core: Any = getattr(model, "model", None)
    if model_core is None:
        raise ValueError("Loaded YOLO model has no underlying .model attribute")

    print("\n" + "=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    model.info(detailed=True, verbose=True)

    try:
        macs, params = get_model_complexity_info(  # type: ignore[arg-type]
            model_core,
            (3, imgsz, imgsz),
            as_strings=True,
            print_per_layer_stat=False,
            verbose=False,
        )
        print(f"\nFLOPs: {macs}")
        print(f"Params: {params}")
    except Exception as e:
        print(f"Warning: Could not compute FLOPs with ptflops: {e}")

    print("\n" + "=" * 60)
    print(f"SPEED BENCHMARK ({iters} iterations, {warmup} warmup)")
    print("=" * 60)

    model.to(device)
    model_core.eval()

    dummy_input = torch.randn(batch, 3, imgsz, imgsz, device=device)

    with torch.inference_mode():
        for _ in range(max(warmup, 1)):
            _ = model(dummy_input, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    with torch.inference_mode():
        if device == "cuda":
            stream = torch.cuda.current_stream()
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(iters):
                starter.record(stream)
                _ = model(dummy_input, verbose=False)
                ender.record(stream)
                torch.cuda.synchronize()
                times.append(starter.elapsed_time(ender) / 1000.0)
        else:
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = model(dummy_input, verbose=False)
                times.append(time.perf_counter() - t0)

    if not times:
        print("No timing samples collected.")
        return

    avg_time = sum(times) / len(times)
    fps = (batch / avg_time) if avg_time > 0 else 0.0

    print(f"Device: {device}")
    print(f"Average inference time: {avg_time * 1000:.2f} ms (per batch)")
    print(f"Throughput: {fps:.2f} images/sec")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Profile HierMamba-YOLO11')
    parser.add_argument('--model', type=str, default='models/hiermamba_yolo11s.yaml',
                        help='Path to model config or weights')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'],
                        help='Device preference')
    parser.add_argument('--iters', type=int, default=100, help='Benchmark iterations')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup iterations')
    parser.add_argument('--batch', type=int, default=1, help='Batch size for benchmark')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found")
        return

    profile_model(  # type: ignore[misc]
        model_path=args.model,
        imgsz=args.imgsz,
        device=args.device,
        iters=args.iters,
        warmup=args.warmup,
        batch=args.batch,
    )


if __name__ == '__main__':
    main()
