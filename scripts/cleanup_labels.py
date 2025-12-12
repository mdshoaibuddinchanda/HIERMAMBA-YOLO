"""Validate and clean dataset labels - identify/fix class 90 issue."""
import sys
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validate_and_fix_labels(label_dir, nc=90, fix=False, dry_run=False):
    """
    Scan all labels for invalid classes.
    
    Args:
        label_dir: Path to labels directory
        nc: Expected number of classes (0 to nc-1 valid)
        fix: Whether to fix invalid classes
        dry_run: Show what would be fixed without modifying
    """
    label_dir = Path(label_dir)
    if not label_dir.exists():
        print(f"✗ Label directory not found: {label_dir}")
        return {"total": 0, "invalid": 0, "fixed": 0}
    
    stats = {
        "total_files": 0,
        "files_with_invalid_classes": 0,
        "total_invalid_labels": 0,
        "fixed_or_removed": 0,
        "invalid_examples": []
    }
    
    label_files = sorted(label_dir.glob("*.txt"))
    print(f"Scanning {len(label_files)} label files...")
    
    for label_file in label_files:
        stats["total_files"] += 1
        lines = []
        has_invalid = False
        fixed_count = 0
        
        with open(label_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    lines.append(line)
                    continue
                
                try:
                    parts = line.split()
                    cls = int(parts[0])
                    
                    if cls >= nc or cls < 0:
                        has_invalid = True
                        stats["total_invalid_labels"] += 1
                        
                        if len(stats["invalid_examples"]) < 10:  # Show first 10
                            stats["invalid_examples"].append({
                                "file": label_file.name,
                                "line": line_num,
                                "class": cls,
                                "expected_range": f"0-{nc-1}"
                            })
                        
                        # Option 1: Remove invalid line
                        if fix and not dry_run:
                            print(f"  Removing line {line_num} (class {cls}): {label_file.name}")
                            fixed_count += 1
                            continue  # Skip this line (remove it)
                        elif fix and dry_run:
                            print(f"  [DRY RUN] Would remove line {line_num} (class {cls}): {label_file.name}")
                            fixed_count += 1
                            continue
                    
                    lines.append(line)
                
                except (ValueError, IndexError) as e:
                    has_invalid = True
                    stats["total_invalid_labels"] += 1
                    if len(stats["invalid_examples"]) < 10:
                        stats["invalid_examples"].append({
                            "file": label_file.name,
                            "line": line_num,
                            "error": str(e)
                        })
        
        if has_invalid:
            stats["files_with_invalid_classes"] += 1
            if fix and fixed_count > 0:
                stats["fixed_or_removed"] += fixed_count
                if not dry_run:
                    # Rewrite with fixed content
                    with open(label_file, 'w') as f:
                        f.write('\n'.join(lines))
                        if lines and lines[-1]:  # Add newline if not empty
                            f.write('\n')
    
    return stats


def main():
    print("="*70)
    print("DATASET LABEL VALIDATION & CLEANUP")
    print("="*70)
    
    data_root = ROOT / "data"
    train_labels = data_root / "labels" / "train"
    val_labels = data_root / "labels" / "val"
    nc = 90
    
    # Dry run first
    print(f"\n[DRY RUN] Scanning for invalid classes (valid range: 0-{nc-1})...\n")
    
    train_stats = validate_and_fix_labels(train_labels, nc=nc, fix=False, dry_run=True)
    val_stats = validate_and_fix_labels(val_labels, nc=nc, fix=False, dry_run=True)
    
    print(f"\n{'='*70}")
    print("VALIDATION REPORT")
    print('='*70)
    
    print(f"\nTRAIN LABELS:")
    print(f"  Total files: {train_stats['total_files']}")
    print(f"  Files with invalid classes: {train_stats['files_with_invalid_classes']}")
    print(f"  Total invalid labels: {train_stats['total_invalid_labels']}")
    
    print(f"\nVAL LABELS:")
    print(f"  Total files: {val_stats['total_files']}")
    print(f"  Files with invalid classes: {val_stats['files_with_invalid_classes']}")
    print(f"  Total invalid labels: {val_stats['total_invalid_labels']}")
    
    total_invalid = train_stats['total_invalid_labels'] + val_stats['total_invalid_labels']
    total_files = train_stats['total_files'] + val_stats['total_files']
    
    print(f"\nTOTAL:")
    print(f"  Files: {total_files}")
    print(f"  Invalid labels: {total_invalid}")
    
    if train_stats['invalid_examples'] or val_stats['invalid_examples']:
        print(f"\nEXAMPLES OF INVALID LABELS:")
        for example in train_stats['invalid_examples']:
            print(f"  {example}")
        for example in val_stats['invalid_examples']:
            print(f"  {example}")
    
    if total_invalid == 0:
        print(f"\n✓ All labels are valid! No fixes needed.")
        return 0
    
    print(f"\n✗ Found {total_invalid} invalid labels that need fixing")
    print(f"\nRun with --fix to remove invalid labels:")
    print(f"  python scripts/cleanup_labels.py --fix")
    
    return 1


if __name__ == "__main__":
    if "--fix" in sys.argv:
        print("\n" + "="*70)
        print("FIXING INVALID LABELS")
        print("="*70)
        
        data_root = ROOT / "data"
        train_labels = data_root / "labels" / "train"
        val_labels = data_root / "labels" / "val"
        nc = 90
        
        print(f"\nProcessing train labels...")
        train_stats = validate_and_fix_labels(train_labels, nc=nc, fix=True, dry_run=False)
        
        print(f"\nProcessing val labels...")
        val_stats = validate_and_fix_labels(val_labels, nc=nc, fix=True, dry_run=False)
        
        print(f"\n{'='*70}")
        print("FIX REPORT")
        print('='*70)
        print(f"Train: Removed {train_stats['fixed_or_removed']} invalid labels")
        print(f"Val: Removed {val_stats['fixed_or_removed']} invalid labels")
        print(f"\nTotal invalid labels removed: {train_stats['fixed_or_removed'] + val_stats['fixed_or_removed']}")
        
        print(f"\n✓ Labels cleaned! Dataset ready for training.")
        print(f"\nNext steps:")
        print(f"  1. Verify: python scripts/verify_dataset.py")
        print(f"  2. Train: python scripts/train.py --cfg configs/train.yaml")
        
        sys.exit(0)
    else:
        sys.exit(main())
