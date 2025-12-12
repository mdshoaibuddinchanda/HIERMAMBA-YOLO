# scripts/train.py
import sys
import os
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # type: ignore[attr-defined]
from utils.loss import STALoss
import yaml
import argparse
import torch
import numpy as np
import random

# Register custom modules with Ultralytics
from models.modules import IRDCB, MambaNeXt, Mamba
import ultralytics.nn.tasks as tasks
tasks.IRDCB = IRDCB
tasks.MambaNeXt = MambaNeXt
tasks.Mamba = Mamba

def set_seed(seed=42):
    """Enforce reproducibility across all random sources"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Warning: deterministic mode reduces performance by ~10%
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✓ Seeds set to {seed} (deterministic mode enabled)")

def main():
    parser = argparse.ArgumentParser(description='Train HierMamba-YOLO11 with STALoss')
    parser.add_argument('--cfg', type=str, required=True, help='Path to config file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    args = parser.parse_args()
    
    # Enforce reproducibility
    set_seed(args.seed)
    
    # Load config
    if not os.path.exists(args.cfg):
        print(f"Error: Config file {args.cfg} not found")
        sys.exit(1)
    
    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Load base config if specified
    if 'include' in cfg:
        for base_cfg in cfg['include']:
            base_path = os.path.join('configs', base_cfg)
            if os.path.exists(base_path):
                with open(base_path, 'r') as f:
                    base = yaml.safe_load(f)
                    # Merge base into cfg (cfg overrides base)
                    cfg = {**base, **cfg}
        cfg.pop('include', None)
    
    print(f"Training HierMamba-YOLO11 with config: {args.cfg}")
    print(f"Model: {cfg['model']}")
    print(f"Pretrained: {cfg.get('pretrained', 'None')}")
    
    # Load model
    model = YOLO(cfg['model'])
    
    # Load pretrained weights if specified
    if 'pretrained' in cfg and cfg['pretrained']:
        print(f"Loading pretrained weights: {cfg['pretrained']}")
        model = model.load(cfg['pretrained'])
    
    # Setup STALoss callback if not disabled
    if 'no_stal' not in cfg.get('name', ''):
        print("Using STALoss for small object detection")
        
        def on_train_start(trainer):
            """Apply STALoss after trainer initializes the model"""
            trainer.loss = STALoss(trainer.model)
        
        # Register callback using new Ultralytics API (v8.2+)
        model.add_callback('on_train_start', on_train_start)
    else:
        print("Using default YOLO loss")
    
    # Train
    results = model.train(**cfg)
    
    print(f"\nTraining complete!")
    print(f"Results saved to: {cfg.get('project', 'results')}/{cfg.get('name', 'exp')}")

if __name__ == '__main__':
    main()
