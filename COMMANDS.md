# HierMamba-YOLO Command Reference

Complete command-line guide with expected outputs for each stage of the pipeline.

---

## 🚀 Quick Start (Full Pipeline)

### Linux/Mac

```bash
bash run_pipeline.sh
```

### Windows

```powershell
.\run_pipeline.ps1
```

**Expected Output:**

```bash
========================================================================
HIERMAMBA-YOLO PIPELINE
========================================================================
[1/7] Checking Python environment...
Python 3.12.0
torch          2.5.1
ultralytics    8.3.2
einops         0.8.0
mamba-ssm      2.2.2

[2/7] Skipping dataset preparation (empty source directories)

[3/7] Verifying dataset integrity...
⚠ No images found in data/images/train
⚠ No images found in data/images/val

[4/7] Running smoke tests...
✓ PASS   Module Imports
✓ PASS   Forward Pass
✓ PASS   STALoss
✓ PASS   Config Loading
✓ PASS   Dataset Format
5/5 tests passed

[5/7] Validating model architectures...
✓ hiermamba_yolo11s.yaml                        PASS
1/1 models passed

[6/7] Skipping training (no images)

[7/7] Pipeline summary
========================================================================
✓ Validation completed successfully

Next steps:
  - Download datasets to data/visdrone and data/coco
  - Run: bash run_pipeline.sh
========================================================================
```

---

## 📋 Individual Commands

### 1. Environment Check

```bash
python --version
pip list | grep -E "torch|ultralytics|einops|mamba"
```

**Expected:**

```bash
Python 3.12.0
torch          2.5.1
ultralytics    8.3.2
einops         0.8.0
mamba-ssm      2.2.2
```

---

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Expected:**

```bash
Requirement already satisfied: torch>=2.0.0
Requirement already satisfied: ultralytics>=8.3.0
...
Successfully installed [packages]
```

---

### 3. Smoke Tests (Pre-Training Validation)

```bash
python scripts/smoke_test.py
```

**Expected:**

```bash
========================================================================
HIERMAMBA-YOLO SMOKE TESTS
========================================================================

[1/5] Module Imports
  ✓ Imported models.modules
  ✓ Imported utils.loss
  ✓ Imported ultralytics

[2/5] Forward Pass
  ✓ Created MockModel (90 classes)
  ✓ Forward pass completed: torch.Size([1, 90, 8400])

[3/5] STALoss
  ✓ STALoss initialized
  ✓ 320px: area_threshold = 64
  ✓ 640px: area_threshold = 256
  ✓ 1280px: area_threshold = 1024
  ✓ Resolution-agnostic scaling works

[4/5] Config Loading
  ✓ Loaded configs/train.yaml
  ✓ Found key: model
  ✓ Found key: data
  ✓ Found key: epochs (300)
  ✓ Found key: patience (20)
  ✓ Found key: seed (42)

[5/5] Dataset Format
  ✓ Loaded data/crowd_small.yaml
  ✓ Found 'path': data
  ✓ Found 'train': images/train
  ✓ Found 'val': images/val
  ✓ Found 'nc': 90
  ✓ Found 'names': 90 classes

========================================================================
5/5 tests passed - ✓ All tests passed! Ready to train.
========================================================================
```

---

### 4. Test All Model YAMLs

```bash
python tests/test_all_models.py
```

**Expected:**

```bash
######################################################################
# HIERMAMBA-YOLO MODEL VALIDATION SUITE
# Testing 1 model(s)
######################################################################

======================================================================
Testing: hiermamba_yolo11s.yaml
======================================================================
Registering custom modules: IRDCB, MambaNeXt, Mamba
Loading model: models/hiermamba_yolo11s.yaml
Using device: cpu
Forward pass completed
- Input shape: (640, 640)
- Strides: tensor([4., 8., 16., 32.])
- Boxes detected: 0

======================================================================
SUMMARY
======================================================================
✓ hiermamba_yolo11s.yaml                        PASS

1/1 models passed

✓ All models passed validation!
```

---

### 5. Verify Dataset Integrity

```bash
python scripts/verify_dataset.py
```

**Expected (empty dataset):**

```bash
======================================================================
DATASET INTEGRITY VERIFICATION
======================================================================
Dataset root: c:\DR2\HierMamba-YOLO\data
Classes: 90
Train images: data\images\train
Val images: data\images\val

----------------------------------------------------------------------
Checking train split...
----------------------------------------------------------------------
⚠ No images found in data\images\train

----------------------------------------------------------------------
Checking val split...
----------------------------------------------------------------------
⚠ No images found in data\images\val

======================================================================
SUMMARY
======================================================================
✓ Dataset is clean - no issues found!
```

**Expected (populated dataset with issues):**

```bash
----------------------------------------------------------------------
Checking train split...
----------------------------------------------------------------------
Found 6471 images
✗ Found 3 issues:
  - 1 corrupted images
  - 2 invalid labels

SUMMARY
======================================================================
✗ Found issues in dataset:

TRAIN:
  Corrupted image: img_001234.jpg - cannot identify image file
  Invalid label: img_005678.txt
    Line 3: class 91 out of range [0, 89]
```

---

### 6. Download Datasets (Automatic)

```bash
python scripts/download_datasets.py
```

**Expected:**

```bash
========================================================================
DATASET DOWNLOAD: VISDRONE + COCO
========================================================================
Target directory: c:\DR2\HierMamba-YOLO\data
Total download size: ~21 GB
Estimated time: 1-2 hours (depends on connection)
========================================================================

========================================================================
DOWNLOADING VISDRONE2019-DET
========================================================================
Downloading train split (~2600 MB)...
VisDrone2019-DET-train.zip: 100%|████████████| 2.60G/2.60G [15:30<00:00]
✓ Downloaded: data/visdrone/VisDrone2019-DET-train.zip
Extracting VisDrone2019-DET-train.zip...
✓ Extracted to data/visdrone

Downloading val split (~260 MB)...
VisDrone2019-DET-val.zip: 100%|████████████| 260M/260M [01:45<00:00]
✓ Downloaded: data/visdrone/VisDrone2019-DET-val.zip
Extracting VisDrone2019-DET-val.zip...
✓ Extracted to data/visdrone

✓ VisDrone2019-DET ready

========================================================================
DOWNLOADING COCO 2017
========================================================================
Downloading train_images (~18000 MB)...
⚠ This is a large file, may take 30-60 minutes
train2017.zip: 100%|████████████| 18.0G/18.0G [45:20<00:00]
✓ Downloaded: data/coco/train2017.zip
Extracting train2017.zip...
✓ Extracted to data/coco

Downloading annotations (~250 MB)...
annotations_trainval2017.zip: 100%|████████████| 250M/250M [02:15<00:00]
✓ Downloaded: data/coco/annotations_trainval2017.zip
Extracting annotations_trainval2017.zip...
✓ Extracted to data/coco

✓ COCO 2017 ready

========================================================================
VERIFYING DATASETS
========================================================================
✓ VisDrone train: 6471 images
✓ VisDrone val: 548 images
✓ COCO train: 118287 images
✓ COCO annotations: instances_train2017.json

✓ All datasets verified

========================================================================
DOWNLOAD COMPLETE
========================================================================

Next steps:
  1. Run: python scripts/prep_data.py
  2. Run: python scripts/verify_dataset.py
  3. Start training: python scripts/train.py --cfg configs/train.yaml
```

---

### 7. Dataset Preparation (Filtering & Remapping)

```bash
python scripts/prep_data.py
```

**Expected:**

```bash
========================================================================
DATASET PREPARATION: VISDRONE + COCO SMALL OBJECTS
========================================================================

Processing VisDrone2019...
  Train: 6471 images -> data/images/train/
  Val: 548 images -> data/images/val/
  Remapping classes 1-10 -> 80-89
  ✓ VisDrone processed

Processing COCO 2017 small objects (area < 1024px²)...
  Loading annotations: instances_train2017.json
  Filtering images with ≥3 small objects...
  Found 42,315 qualifying images
  Copying to data/images/train/
  ✓ COCO processed

========================================================================
DATASET SUMMARY
========================================================================
Train: 48,786 images (6,471 VisDrone + 42,315 COCO)
Val: 548 images (VisDrone only)
Classes: 90 (0-79 COCO, 80-89 VisDrone)
========================================================================
```

---

### 8. Training

```bash
python scripts/train.py --cfg configs/train.yaml
```

**Expected:**

```bash
Setting global seed: 42
Ultralytics YOLOv11.0.0 🚀 Python-3.12.0 torch-2.5.1 CPU
Model: models/hiermamba_yolo11s.yaml
Dataset: data/crowd_small.yaml
Epochs: 300, Batch: 16, Image size: 640

Epoch   GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
  1/300     2.41G      1.245      2.156      1.089         48        640: 100%|█| 3049/3049
  2/300     2.41G      1.198      2.043      1.067         52        640: 100%|█| 3049/3049
  ...
150/300     2.41G      0.645      0.872      0.823         45        640: 100%|█| 3049/3049

300 epochs completed in 48.3 hours.
Optimizer stripped from runs/detect/train/weights/last.pt, 23.4MB
Optimizer stripped from runs/detect/train/weights/best.pt, 23.4MB

Results saved to runs/detect/train
✓ Training complete
```

---

### 9. Validation

```bash
python scripts/val.py --weights runs/detect/train/weights/best.pt
```

**Expected:**

```bash
Validating runs/detect/train/weights/best.pt on crowd_small.yaml...
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                   all        548      12453      0.723      0.681      0.742      0.512
                person        548       3421      0.812      0.756      0.823      0.598
                   car        548       2156      0.745      0.698      0.761      0.534
                ...
          pedestrian        548        412      0.687      0.621      0.702      0.445

Speed: 0.5ms preprocess, 12.3ms inference, 2.1ms postprocess per image
Results saved to runs/detect/val
```

---

### 10. Export to ONNX

```bash
python scripts/export.py --weights runs/detect/train/weights/best.pt --format onnx
```

**Expected:**

```bash
Exporting runs/detect/train/weights/best.pt to ONNX format...
ONNX: export success ✅ 2.3s, saved as runs/detect/train/weights/best.onnx (46.8 MB)

Export complete
Model: runs/detect/train/weights/best.onnx
Input: (1, 3, 640, 640)
Output: (1, 90, 8400)
```

---

### 11. Profile Model (FLOPs/Speed)

```bash
python scripts/model_profile.py
```

**Expected:**

```bash
========================================================================
MODEL PROFILING: hiermamba_yolo11s.yaml
========================================================================
Device: CPU
Image size: 640x640

Layer                                  Type      Params    GFLOPs   Time(ms)
────────────────────────────────────────────────────────────────────────────
0                                      Conv       1,392     0.36       2.1
1                                      IRDCB     12,544     1.23       5.4
2                                      Conv       4,608     1.19       3.2
...
23                                     Detect    89,760     0.12       1.8

────────────────────────────────────────────────────────────────────────────
Total Parameters: 8.2M
Total GFLOPs: 18.4
Inference Time: 95.3ms (10.5 FPS)
Memory: 234.5 MB
```

---

## 🔧 Troubleshooting Commands

### Check CUDA availability

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

### Test single module

```bash
python -c "from models.modules import IRDCB; import torch; x = torch.randn(1,64,40,40); m = IRDCB(64,128); print(m(x).shape)"
```

### Verify model loading

```bash
python tests/full_model_forward_test.py --model models/hiermamba_yolo11s.yaml --size 640
```

### Check dataset class distribution

```bash
python -c "import yaml; d=yaml.safe_load(open('data/crowd_small.yaml')); print(f'Classes: {d[\"nc\"]}\\nNames: {d[\"names\"][:10]}...')"
```

---

## 📊 Expected Training Timeline

| Stage | Duration | Description |
|-------|----------|-------------|
| Dataset download | ~30 min | VisDrone (2.6GB) + COCO (18GB) |
| prep_data.py | ~10 min | Filter + copy ~49k images |
| verify_dataset.py | ~5 min | Check 49k images/labels |
| Training (300 epochs) | ~48 hours | GTX 1080 Ti, batch=16 |
| Validation | ~2 min | 548 val images |
| Export ONNX | ~5 sec | Model conversion |

---

## 🎯 Success Criteria

✅ **Smoke tests:** 5/5 pass  
✅ **Model validation:** All YAMLs forward pass  
✅ **Dataset integrity:** 0 corrupted images/labels  
✅ **Training convergence:** box_loss < 0.7, cls_loss < 1.0  
✅ **mAP@0.5:** > 0.70 on crowd_small val set  
✅ **Inference speed:** > 100 FPS (GPU), > 10 FPS (CPU)  

---

## 💡 Tips

- **Skip data prep:** `.\run_pipeline.ps1 -SkipDataPrep` (if dataset ready)
- **Skip training:** `.\run_pipeline.ps1 -SkipTraining` (validation only)
- **Resume training:** Add `resume=True` to configs/train.yaml
- **Change device:** Edit configs/train.yaml `device: 0` (GPU) or `device: cpu`
- **Reduce memory:** Lower `batch: 8` in configs/train.yaml
- **Faster training:** Reduce `epochs: 100` for testing
