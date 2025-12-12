# scripts/prep_data.py
"""
Dataset preparation for HierMamba-YOLO11
Fuses VisDrone2019 + COCO2017 small-object subset for optimal UAV detection training

Dataset sources:
- VisDrone2019: https://github.com/VisDrone/VisDrone-Dataset (10,209 images, 10 classes)
- COCO 2017: https://cocodataset.org/#download (train2017 + instances_train2017.json)
"""
import os
import json
import shutil
import yaml
from pathlib import Path
import argparse
from tqdm import tqdm


def process_visdrone(visdrone_path, output_img_dir, output_lbl_dir, split='train'):
    """
    Process VisDrone2019 annotations to YOLO format
    VisDrone format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    VisDrone classes: 0=ignored, 1=pedestrian, 2=people, 3=bicycle, 4=car, 5=van, 6=truck,
                      7=tricycle, 8=awning-tricycle, 9=bus, 10=motor, 11=others
    """
    visdrone_split_path = visdrone_path / f'VisDrone2019-DET-{split}'
    img_src = visdrone_split_path / 'images'
    ann_src = visdrone_split_path / 'annotations'
    
    if not img_src.exists() or not ann_src.exists():
        print(f"Warning: VisDrone {split} not found at {visdrone_split_path}")
        return 0
    
    # VisDrone class mapping (1-indexed in annotation, shift to 80+ for YOLO label space)
    visdrone_class_offset = 80  # COCO has 80 classes (0-79), VisDrone starts at 80
    
    count = 0
    for ann_file in tqdm(list(ann_src.glob('*.txt')), desc=f'Processing VisDrone {split}'):
        img_file = img_src / f"{ann_file.stem}.jpg"
        if not img_file.exists():
            continue
        
        # Copy image
        shutil.copy2(img_file, output_img_dir / img_file.name)
        
        # Convert annotation
        yolo_labels = []
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 6:
                    continue
                
                bbox_left, bbox_top, bbox_width, bbox_height = map(int, parts[:4])
                category = int(parts[5])
                
                # VisDrone classes: 0=ignored, 1-10=valid, 11=others
                # Map ONLY 1-10 to YOLO space (80-89)
                # Skip category 0 (ignored) and 11 (ambiguous)
                if category < 1 or category > 10:  # Only valid VisDrone classes
                    continue
                if bbox_width <= 0 or bbox_height <= 0:
                    continue
                
                # Read image dimensions (assume VisDrone is mostly 1920×1080 or read from image)
                # For robustness, we'll use a standard size or read actual image
                try:
                    from PIL import Image
                    with Image.open(img_file) as img:
                        img_w, img_h = img.size
                except:
                    img_w, img_h = 1920, 1080  # VisDrone default
                
                # Convert to YOLO format (normalized x_center, y_center, width, height)
                x_center = (bbox_left + bbox_width / 2) / img_w
                y_center = (bbox_top + bbox_height / 2) / img_h
                norm_width = bbox_width / img_w
                norm_height = bbox_height / img_h
                
                # Map VisDrone class to YOLO label space (category 1-11 → 80-90)
                yolo_class = visdrone_class_offset + category - 1
                
                yolo_labels.append(f"{yolo_class} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}")
        
        # Write YOLO label file
        if yolo_labels:
            label_path = output_lbl_dir / f"{ann_file.stem}.txt"
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_labels))
            count += 1
    
    return count


def process_coco_small_objects(coco_path, output_img_dir, output_lbl_dir, split='train', area_threshold=1024):
    """
    Filter COCO 2017 for small objects (area < 32×32 = 1024 pixels at 640×640)
    COCO format: instances_train2017.json with bbox in [x, y, width, height] (absolute pixels)
    """
    if split == 'train':
        img_src = coco_path / 'train2017'
        ann_file = coco_path / 'annotations' / 'instances_train2017.json'
    else:
        img_src = coco_path / 'val2017'
        ann_file = coco_path / 'annotations' / 'instances_val2017.json'
    
    if not img_src.exists() or not ann_file.exists():
        print(f"Warning: COCO {split} not found at {coco_path}")
        return 0
    
    print(f"Loading COCO {split} annotations...")
    with open(ann_file, 'r') as f:
        coco_data = json.load(f)
    
    # Build image ID to filename and dimensions map
    img_info = {img['id']: {'file_name': img['file_name'], 'width': img['width'], 'height': img['height']}
                for img in coco_data['images']}
    
    # Group annotations by image ID and filter for small objects
    small_obj_images = {}
    for ann in tqdm(coco_data['annotations'], desc=f'Filtering COCO {split} small objects'):
        img_id = ann['image_id']
        category_id = ann['category_id']
        bbox = ann['bbox']  # [x, y, width, height] in absolute pixels
        
        area = bbox[2] * bbox[3]
        
        # Filter: only keep objects with area < threshold
        if area < area_threshold and bbox[2] > 0 and bbox[3] > 0:
            if img_id not in small_obj_images:
                small_obj_images[img_id] = []
            small_obj_images[img_id].append({
                'category_id': category_id - 1,  # COCO is 1-indexed, YOLO is 0-indexed
                'bbox': bbox
            })
    
    # Filter: only keep images with at least 3 small objects (dense small-object scenes)
    filtered_images = {img_id: anns for img_id, anns in small_obj_images.items() if len(anns) >= 3}
    
    print(f"Found {len(filtered_images)} images with ≥3 small objects (< {area_threshold} px²)")
    
    count = 0
    for img_id, annotations in tqdm(filtered_images.items(), desc=f'Copying COCO {split} subset'):
        info = img_info.get(img_id)
        if not info:
            continue
        
        src_img = img_src / info['file_name']
        if not src_img.exists():
            continue
        
        # Copy image
        shutil.copy2(src_img, output_img_dir / src_img.name)
        
        # Convert annotations to YOLO format
        img_w, img_h = info['width'], info['height']
        yolo_labels = []
        
        for ann in annotations:
            x, y, w, h = ann['bbox']
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_width = w / img_w
            norm_height = h / img_h
            
            yolo_class = ann['category_id']
            yolo_labels.append(f"{yolo_class} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}")
        
        # Write YOLO label file
        label_path = output_lbl_dir / f"{src_img.stem}.txt"
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_labels))
        count += 1
    
    return count


def create_crowd_small_dataset():
    """
    Fuse VisDrone2019 + COCO2017 small-object subset
    """
    print("="*60)
    print("HierMamba-YOLO11 Dataset Preparation")
    print("Fusing VisDrone2019 + COCO small-object subset")
    print("="*60)
    
    data_dir = Path('data')
    img_dir = data_dir / 'images'
    lbl_dir = data_dir / 'labels'
    
    # Create output directories
    for split in ['train', 'val']:
        (img_dir / split).mkdir(parents=True, exist_ok=True)
        (lbl_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Check source datasets
    coco_path = data_dir / 'coco'
    visdrone_path = data_dir / 'visdrone'
    
    if not coco_path.exists():
        print(f"\n⚠️  COCO dataset not found at {coco_path}")
        print("   Download: https://cocodataset.org/#download")
        print("   Required: train2017.zip, val2017.zip, annotations_trainval2017.zip")
    
    if not visdrone_path.exists():
        print(f"\n⚠️  VisDrone dataset not found at {visdrone_path}")
        print("   Download: https://github.com/VisDrone/VisDrone-Dataset")
        print("   Required: VisDrone2019-DET-train, VisDrone2019-DET-val")
    
    if not coco_path.exists() and not visdrone_path.exists():
        print("\n❌ No datasets found. Please download at least one dataset.")
        return None
    
    # Process datasets
    total_train = 0
    total_val = 0
    
    if visdrone_path.exists():
        print("\n" + "="*60)
        print("Processing VisDrone2019 (primary UAV benchmark)")
        print("="*60)
        train_count = process_visdrone(visdrone_path, img_dir / 'train', lbl_dir / 'train', 'train')
        val_count = process_visdrone(visdrone_path, img_dir / 'val', lbl_dir / 'val', 'val')
        total_train += train_count
        total_val += val_count
        print(f"✓ VisDrone: {train_count} train, {val_count} val images")
    
    if coco_path.exists():
        print("\n" + "="*60)
        print("Processing COCO 2017 small-object subset (area < 1024 px²)")
        print("="*60)
        train_count = process_coco_small_objects(coco_path, img_dir / 'train', lbl_dir / 'train', 'train')
        val_count = process_coco_small_objects(coco_path, img_dir / 'val', lbl_dir / 'val', 'val')
        total_train += train_count
        total_val += val_count
        print(f"✓ COCO small: {train_count} train, {val_count} val images")
    
    # Generate unified YAML config
    config = {
        'path': str(data_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 90,
        'names': [
            # COCO classes 0-79
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
            'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
            'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
            # VisDrone classes 80-89 (mapped from original 1-10)
            'pedestrian', 'people', 'vd_bicycle', 'vd_car', 'van', 'vd_truck', 'tricycle',
            'awning-tricycle', 'vd_bus', 'motor'
        ]
    }
    
    yaml_path = data_dir / 'crowd_small.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print("\n" + "="*60)
    print("✓ Dataset Preparation Complete!")
    print("="*60)
    print(f"Total images: {total_train} train, {total_val} val")
    print(f"Config saved: {yaml_path}")
    print(f"\nNext step: python scripts/train.py --cfg configs/train.yaml")
    
    return yaml_path


def main():
    parser = argparse.ArgumentParser(
        description='Prepare fused VisDrone + COCO small-object dataset for HierMamba-YOLO11',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Dataset Requirements:
  VisDrone2019: https://github.com/VisDrone/VisDrone-Dataset
    Place in: data/visdrone/VisDrone2019-DET-{train,val}/
  
  COCO 2017: https://cocodataset.org/#download
    Place in: data/coco/{train2017,val2017,annotations}/

Expected structure:
  data/
    ├── coco/
    │   ├── train2017/       (118k images)
    │   ├── val2017/         (5k images)
    │   └── annotations/
    │       ├── instances_train2017.json
    │       └── instances_val2017.json
    └── visdrone/
        ├── VisDrone2019-DET-train/
        │   ├── images/      (6,471 images)
        │   └── annotations/ (txt files)
        └── VisDrone2019-DET-val/
            ├── images/      (548 images)
            └── annotations/ (txt files)
"""
    )
    args = parser.parse_args()
    
    create_crowd_small_dataset()


if __name__ == '__main__':
    main()
