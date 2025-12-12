"""Verify dataset integrity: check for corrupted images and invalid labels."""
import sys
from pathlib import Path
from PIL import Image
import yaml
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))


def verify_image(img_path):
    """Check if image can be loaded without corruption."""
    try:
        with Image.open(img_path) as img:
            img.verify()  # Check for corruption
        # Re-open to actually load data (verify() doesn't load pixels)
        with Image.open(img_path) as img:
            img.load()
        return None  # No error
    except Exception as e:
        return str(e)


def verify_label(label_path, nc):
    """Check if label file has valid YOLO format."""
    errors = []
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            return None  # Empty label is valid (no objects)
        
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                errors.append(f"Line {i}: Expected 5+ values, got {len(parts)}")
                continue
            
            try:
                cls_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Validate ranges
                if not (0 <= cls_id < nc):
                    errors.append(f"Line {i}: class {cls_id} out of range [0, {nc-1}]")
                if not (0 <= x_center <= 1):
                    errors.append(f"Line {i}: x_center {x_center} not in [0,1]")
                if not (0 <= y_center <= 1):
                    errors.append(f"Line {i}: y_center {y_center} not in [0,1]")
                if not (0 < width <= 1):
                    errors.append(f"Line {i}: width {width} not in (0,1]")
                if not (0 < height <= 1):
                    errors.append(f"Line {i}: height {height} not in (0,1]")
                    
            except ValueError as e:
                errors.append(f"Line {i}: {e}")
        
        return errors if errors else None
    
    except Exception as e:
        return [f"Failed to read: {e}"]


def main():
    # Load dataset config
    dataset_yaml = ROOT / "data" / "crowd_small.yaml"
    if not dataset_yaml.exists():
        print(f"Error: Dataset YAML not found: {dataset_yaml}")
        return 1
    
    with open(dataset_yaml, 'r') as f:
        data = yaml.safe_load(f)
    
    data_root = ROOT / data['path']
    train_dir = data_root / data['train']
    val_dir = data_root / data['val']
    nc = data['nc']
    
    print(f"\n{'='*70}")
    print("DATASET INTEGRITY VERIFICATION")
    print('='*70)
    print(f"Dataset root: {data_root}")
    print(f"Classes: {nc}")
    print(f"Train images: {train_dir}")
    print(f"Val images: {val_dir}")
    
    issues = defaultdict(list)
    
    for split_name, img_dir in [("train", train_dir), ("val", val_dir)]:
        if not img_dir.exists():
            issues[split_name].append(f"Directory not found: {img_dir}")
            continue
        
        print(f"\n{'-'*70}")
        print(f"Checking {split_name} split...")
        print('-'*70)
        
        # Get image and label paths
        img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        label_dir = img_dir.parent.parent / "labels" / split_name
        
        if not label_dir.exists():
            issues[split_name].append(f"Label directory not found: {label_dir}")
            continue
        
        if not img_paths:
            print(f"⚠ No images found in {img_dir}")
            continue
        
        print(f"Found {len(img_paths)} images")
        
        corrupted_images = 0
        invalid_labels = 0
        missing_labels = 0
        orphaned_labels = 0
        
        # Check each image
        for img_path in img_paths:
            # Check image integrity
            error = verify_image(img_path)
            if error:
                issues[split_name].append(f"Corrupted image: {img_path.name} - {error}")
                corrupted_images += 1
                continue
            
            # Check corresponding label
            label_path = label_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                issues[split_name].append(f"Missing label: {label_path.name} for {img_path.name}")
                missing_labels += 1
                continue
            
            # Validate label format
            errors = verify_label(label_path, nc)
            if errors:
                issues[split_name].append(f"Invalid label: {label_path.name}")
                for err in errors:
                    issues[split_name].append(f"  {err}")
                invalid_labels += 1
        
        # Check for orphaned labels (labels without images)
        label_paths = sorted(label_dir.glob("*.txt"))
        img_stems = {p.stem for p in img_paths}
        for label_path in label_paths:
            if label_path.stem not in img_stems:
                issues[split_name].append(f"Orphaned label: {label_path.name} (no matching image)")
                orphaned_labels += 1
        
        # Summary for this split
        total_issues = corrupted_images + invalid_labels + missing_labels + orphaned_labels
        if total_issues == 0:
            print(f"✓ All {len(img_paths)} images and labels are valid")
        else:
            print(f"✗ Found {total_issues} issues:")
            if corrupted_images > 0:
                print(f"  - {corrupted_images} corrupted images")
            if invalid_labels > 0:
                print(f"  - {invalid_labels} invalid labels")
            if missing_labels > 0:
                print(f"  - {missing_labels} missing labels")
            if orphaned_labels > 0:
                print(f"  - {orphaned_labels} orphaned labels")
    
    # Final summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    
    if not any(issues.values()):
        print("✓ Dataset is clean - no issues found!")
        return 0
    else:
        print(f"✗ Found issues in dataset:\n")
        for split_name, split_issues in issues.items():
            if split_issues:
                print(f"\n{split_name.upper()}:")
                for issue in split_issues[:50]:  # Limit output
                    print(f"  {issue}")
                if len(split_issues) > 50:
                    print(f"  ... and {len(split_issues)-50} more issues")
        
        print(f"\nTotal issues: {sum(len(v) for v in issues.values())}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
