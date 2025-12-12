# scripts/val.py
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # type: ignore[attr-defined]
from utils.plot_utils import (
    plot_ablation_table, plot_pr_curve,
    plot_confusion_matrix, generate_cam, viz_predictions
)
import argparse

# Register custom modules with Ultralytics
from models.modules import IRDCB, MambaNeXt, Mamba
import ultralytics.nn.tasks as tasks
tasks.IRDCB = IRDCB
tasks.MambaNeXt = MambaNeXt
tasks.Mamba = Mamba

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
args = parser.parse_args()

model = YOLO(args.model)
metrics = model.val(data='data/crowd_small.yaml', plots=False)

# 1. Ablation table (update numbers after your runs)
plot_ablation_table([
    ['YOLOv11s',          47.5, 7.0, 128],
    ['+IRDCB only',      49.1, 6.8, 132],
    ['MambaNeXt only',    50.3, 7.1, 130],
    ['Full HierMamba-v11',53.8, 7.2, 160],
])

# 2. PR curve (use mAP50 for labeling)
plot_pr_curve(metrics.box.mp, metrics.box.mr, metrics.box.map50)

# 3. Confusion matrix
plot_confusion_matrix(metrics.confusion_matrix, list(model.names.values()))

# 4. Visual proofs
generate_cam(model, 'data/images/val/0000000001.jpg')          # change to any val image
viz_predictions(model, 'data/images/val/0000000001.jpg')

print("All plots saved to results/visuals/")
