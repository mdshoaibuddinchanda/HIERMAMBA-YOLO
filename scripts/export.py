# scripts/export.py
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # type: ignore[attr-defined]
import argparse
import os

# Register custom modules with Ultralytics
from models.modules import IRDCB, MambaNeXt, Mamba
import ultralytics.nn.tasks as tasks
tasks.IRDCB = IRDCB
tasks.MambaNeXt = MambaNeXt
tasks.Mamba = Mamba

def main():
    parser = argparse.ArgumentParser(description='Export HierMamba-YOLO11 to ONNX')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model (.pt)')
    parser.add_argument('--format', type=str, default='onnx', 
                        choices=['onnx', 'torchscript', 'tflite', 'engine'],
                        help='Export format')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--half', action='store_true', help='FP16 half-precision export')
    parser.add_argument('--dynamic', action='store_true', help='Dynamic batch size (ONNX only)')
    parser.add_argument('--simplify', action='store_true', help='Simplify ONNX model')
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found")
        return
    
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    
    print(f"Exporting to {args.format.upper()}...")
    
    export_args = {
        'format': args.format,
        'imgsz': args.imgsz,
        'half': args.half,
    }
    
    if args.format == 'onnx':
        export_args['dynamic'] = args.dynamic
        export_args['simplify'] = args.simplify
    
    export_path = model.export(**export_args)
    
    print(f"\n✓ Export complete!")
    print(f"✓ Saved to: {export_path}")
    
    # Print model info
    if args.format == 'onnx':
        try:
            import onnx
            model_onnx = onnx.load(export_path)
            print(f"✓ ONNX version: {model_onnx.opset_import[0].version}")
            print(f"✓ Input shape: {[d.dim_value for d in model_onnx.graph.input[0].type.tensor_type.shape.dim]}")
        except:
            pass

if __name__ == '__main__':
    main()
