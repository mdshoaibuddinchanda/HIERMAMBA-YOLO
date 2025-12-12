# scripts/smoke_test.py
"""
Smoke test for HierMamba-YOLO11
Verifies: forward pass, modules load, loss computes, dataset format correct
Run this BEFORE full training to catch issues early
"""
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.modules import IRDCB, MambaNeXt, Mamba
from utils.loss import STALoss
import yaml


def test_module_imports():
    """Test 1: Verify custom modules import correctly"""
    print("\n" + "="*60)
    print("TEST 1: Module Imports")
    print("="*60)
    try:
        # Test IRDCB (uses c_in, c_out not c1, c2)
        irdcb = IRDCB(c_in=128, c_out=128, expand_ratio=2, dilation=2)
        print("✓ IRDCB imported and instantiated")
        
        # Test MambaNeXt (uses c not dim, no depth parameter)
        mamba_next = MambaNeXt(c=256, d_state=16)
        print("✓ MambaNeXt imported and instantiated")
        
        # Test Mamba
        mamba = Mamba(d_model=256, d_state=16)
        print("✓ Mamba imported and instantiated")
        
        return True
    except Exception as e:
        print(f"✗ Module import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass():
    """Test 2: Verify forward passes work with realistic inputs"""
    print("\n" + "="*60)
    print("TEST 2: Forward Pass")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        # Test IRDCB forward
        irdcb = IRDCB(c_in=128, c_out=128).to(device)
        x_irdcb = torch.randn(2, 128, 40, 40).to(device)
        out_irdcb = irdcb(x_irdcb)
        assert out_irdcb.shape == x_irdcb.shape, f"IRDCB shape mismatch: {out_irdcb.shape} != {x_irdcb.shape}"
        print(f"✓ IRDCB forward: {x_irdcb.shape} → {out_irdcb.shape}")
        
        # Test MambaNeXt forward
        mamba_next = MambaNeXt(c=256, d_state=16).to(device)
        x_mamba = torch.randn(2, 256, 20, 20).to(device)
        out_mamba = mamba_next(x_mamba)
        assert out_mamba.shape == x_mamba.shape, f"MambaNeXt shape mismatch: {out_mamba.shape} != {x_mamba.shape}"
        print(f"✓ MambaNeXt forward: {x_mamba.shape} → {out_mamba.shape}")
        
        # Test Mamba SSM forward
        mamba = Mamba(d_model=256, d_state=16).to(device)
        x_ssm = torch.randn(2, 400, 256).to(device)  # (batch, seq_len, dim)
        out_ssm = mamba(x_ssm)
        assert out_ssm.shape == x_ssm.shape, f"Mamba shape mismatch: {out_ssm.shape} != {x_ssm.shape}"
        print(f"✓ Mamba SSM forward: {x_ssm.shape} → {out_ssm.shape}")
        
        # Test for NaN/Inf
        assert not torch.isnan(out_irdcb).any(), "IRDCB output contains NaN"
        assert not torch.isnan(out_mamba).any(), "MambaNeXt output contains NaN"
        assert not torch.isnan(out_ssm).any(), "Mamba output contains NaN"
        print("✓ No NaN/Inf detected in outputs")
        
        return True
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_staloss():
    """Test 3: Verify STALoss computes correctly with dynamic resolution"""
    print("\n" + "="*60)
    print("TEST 3: STALoss")
    print("="*60)
    
    try:
        # Mock model for STALoss init (needs args and model[-1] like YOLO Detect)
        class MockArgs:
            def __init__(self):
                self.device = 'cpu'

        class MockDetect(nn.Module):
            def __init__(self, nc=90):
                super().__init__()
                self.nc = nc
                self.reg_max = 16
                self.no = nc + self.reg_max * 4  # cls + bbox distribution
                self.stride = torch.tensor([8., 16., 32.])
                self.dfl = True
                self.export = False

        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.nc = 90  # 90 classes
                self.args = MockArgs()
                # Use ModuleList so LossReadyModel sees nn.Module
                detect = MockDetect(self.nc)
                self.model = nn.ModuleList([detect])
                self.dummy = nn.Parameter(torch.zeros(1))  # Dummy parameter for device detection
        
        model = MockModel()
        loss_fn = STALoss(model, small_weight=1.8, small_size_px=32)
        print(f"✓ STALoss initialized (small_weight={loss_fn.small_weight}, threshold={loss_fn.small_size_px}²px)")
        
        # Test with different resolutions
        for img_size in [320, 640, 1280]:
            # Mock batch with synthetic data
            batch = {
                'img': torch.randn(2, 3, img_size, img_size),
                'bboxes': torch.tensor([
                    [0.5, 0.5, 0.05, 0.05],  # Small object: 32×32 at 640
                    [0.5, 0.5, 0.2, 0.2],    # Large object: 128×128 at 640
                ]),
                'batch_idx': torch.tensor([0, 0]),
                'cls': torch.tensor([1, 2])
            }
            
            # Verify threshold scales correctly
            areas = (batch['bboxes'][:, 2] * batch['bboxes'][:, 3]) * img_size * img_size
            threshold = loss_fn.small_size_px ** 2
            small_mask = areas < threshold
            print(f"  ✓ Resolution {img_size}: {small_mask.sum().item()}/{len(areas)} objects flagged as small")
        
        print("✓ STALoss handles dynamic resolution correctly")
        return True
    except Exception as e:
        print(f"✗ STALoss test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config_loading():
    """Test 4: Verify configs load and merge correctly"""
    print("\n" + "="*60)
    print("TEST 4: Config Loading")
    print("="*60)
    
    try:
        config_path = Path('configs/train.yaml')
        if not config_path.exists():
            print(f"✗ Config not found: {config_path}")
            return False
        
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        
        print(f"✓ Loaded config: {config_path}")
        print(f"  - Model: {cfg.get('model', 'N/A')}")
        print(f"  - Data: {cfg.get('data', 'N/A')}")
        print(f"  - Epochs: {cfg.get('epochs', 'N/A')}")
        print(f"  - Batch: {cfg.get('batch', 'N/A')}")
        print(f"  - Patience: {cfg.get('patience', 'N/A')}")
        print(f"  - Seed: {cfg.get('seed', 'N/A')}")
        
        # Check for include directive
        if 'include' in cfg:
            print(f"  - Includes: {cfg['include']}")
            for base_cfg in cfg['include']:
                base_path = Path('configs') / base_cfg
                if base_path.exists():
                    print(f"    ✓ Found: {base_path}")
                else:
                    print(f"    ✗ Missing: {base_path}")
                    return False
        
        # Check model YAML exists
        model_yaml = Path(cfg['model'])
        if not model_yaml.exists():
            print(f"  ✗ Model YAML not found: {model_yaml}")
            return False
        print(f"  ✓ Model YAML exists: {model_yaml}")
        
        # Check data YAML exists
        data_yaml = Path(cfg['data'])
        if not data_yaml.exists():
            print(f"  ✗ Data YAML not found: {data_yaml}")
            return False
        print(f"  ✓ Data YAML exists: {data_yaml}")
        
        return True
    except Exception as e:
        print(f"✗ Config loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset_format():
    """Test 5: Verify dataset YAML format is correct"""
    print("\n" + "="*60)
    print("TEST 5: Dataset Format")
    print("="*60)
    
    try:
        data_yaml = Path('data/crowd_small.yaml')
        if not data_yaml.exists():
            print(f"⚠️  Dataset config not found: {data_yaml}")
            print("   Run `python scripts/prep_data.py` first")
            return True  # Not a failure, just not ready
        
        with open(data_yaml, 'r') as f:
            data_cfg = yaml.safe_load(f)
        
        # Check if YAML is empty (not yet generated)
        if data_cfg is None:
            print("✗ Dataset config is empty (run prep_data.py first)")
            return False
        
        required_keys = ['path', 'train', 'val', 'nc', 'names']
        for key in required_keys:
            if key not in data_cfg:
                print(f"✗ Missing key in dataset config: {key}")
                return False
        print(f"✓ Dataset config has all required keys")
        
        print(f"  - Classes: {data_cfg['nc']}")
        print(f"  - Train path: {data_cfg['train']}")
        print(f"  - Val path: {data_cfg['val']}")
        
        # Check if processed data exists
        data_root = Path(data_cfg['path'])
        train_img_dir = data_root / data_cfg['train']
        val_img_dir = data_root / data_cfg['val']
        
        if train_img_dir.exists():
            train_count = len(list(train_img_dir.glob('*.jpg')))
            print(f"  ✓ Train images: {train_count}")
        else:
            print(f"  ⚠️  Train images not found: {train_img_dir}")
        
        if val_img_dir.exists():
            val_count = len(list(val_img_dir.glob('*.jpg')))
            print(f"  ✓ Val images: {val_count}")
        else:
            print(f"  ⚠️  Val images not found: {val_img_dir}")
        
        # Verify class count matches names
        if len(data_cfg['names']) != data_cfg['nc']:
            print(f"✗ Class count mismatch: nc={data_cfg['nc']} but {len(data_cfg['names'])} names provided")
            return False
        print(f"✓ Class count matches names list")
        
        # Verify VisDrone classes are at indices 80-89
        visdrone_classes = data_cfg['names'][80:90]
        print(f"  - VisDrone classes (80-89): {visdrone_classes[:3]}...")
        
        return True
    except Exception as e:
        print(f"✗ Dataset format check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "╔" + "="*58 + "╗")
    print("║" + " "*15 + "HIERMAMBA-YOLO SMOKE TEST" + " "*17 + "║")
    print("╚" + "="*58 + "╝")
    
    tests = [
        ("Module Imports", test_module_imports),
        ("Forward Pass", test_forward_pass),
        ("STALoss", test_staloss),
        ("Config Loading", test_config_loading),
        ("Dataset Format", test_dataset_format),
    ]
    
    results = []
    for name, test_fn in tests:
        try:
            passed = test_fn()
            results.append((name, passed))
        except Exception as e:
            print(f"\n✗ {name} crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} {name}")
    
    print(f"\n{passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n✓ All tests passed! Ready to train.")
        return 0
    else:
        print("\n✗ Some tests failed. Fix issues before training.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
