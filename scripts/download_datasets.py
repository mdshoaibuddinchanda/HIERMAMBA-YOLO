"""Download VisDrone and COCO datasets automatically."""
import sys
from pathlib import Path
import urllib.request
import zipfile
import tarfile
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


class DownloadProgressBar(tqdm):
    """Progress bar for urllib downloads."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def extract_zip(zip_path, extract_to):
    """Extract zip file with progress bar."""
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"✓ Extracted to {extract_to}")


def extract_tar(tar_path, extract_to):
    """Extract tar file with progress bar."""
    print(f"Extracting {tar_path.name}...")
    with tarfile.open(tar_path, 'r') as tar_ref:
        tar_ref.extractall(extract_to)
    print(f"✓ Extracted to {extract_to}")


def download_visdrone():
    """Download VisDrone2019-DET dataset."""
    print("\n" + "="*70)
    print("DOWNLOADING VISDRONE2019-DET")
    print("="*70)
    
    visdrone_dir = DATA_DIR / "visdrone"
    visdrone_dir.mkdir(parents=True, exist_ok=True)
    
    # Updated URLs - VisDrone moved to direct links
    datasets = {
        "train": {
            "url": "https://drive.usercontent.google.com/download?id=1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn&export=download&confirm=t",
            "filename": "VisDrone2019-DET-train.zip",
            "size_mb": 2600,
            "manual_url": "https://github.com/VisDrone/VisDrone-Dataset"
        },
        "val": {
            "url": "https://drive.usercontent.google.com/download?id=1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59&export=download&confirm=t",
            "filename": "VisDrone2019-DET-val.zip",
            "size_mb": 260,
            "manual_url": "https://github.com/VisDrone/VisDrone-Dataset"
        }
    }
    
    for split, info in datasets.items():
        zip_path = visdrone_dir / info["filename"]
        
        # Check if already extracted
        extract_dir = visdrone_dir / f"VisDrone2019-DET-{split}"
        if extract_dir.exists() and len(list(extract_dir.glob("**/*.jpg"))) > 0:
            print(f"✓ {split} already exists ({extract_dir})")
            continue
        
        # Download if not exists
        if not zip_path.exists():
            print(f"\nDownloading {split} split (~{info['size_mb']} MB)...")
            print(f"⚠ Note: Large file from Google Drive, may require manual download if fails")
            try:
                download_url(info["url"], zip_path)
                print(f"✓ Downloaded: {zip_path}")
            except Exception as e:
                print(f"✗ Automatic download failed: {e}")
                print(f"\n⚠ MANUAL DOWNLOAD REQUIRED:")
                print(f"  1. Visit: {info['manual_url']}")
                print(f"  2. Download '{info['filename']}' for {split} split")
                print(f"  3. Place in: {visdrone_dir}")
                print(f"  4. Re-run this script to extract")
                print(f"\n  Or use direct link (may need browser):")
                print(f"  {info['url']}")
                return False
        else:
            print(f"✓ {zip_path.name} already downloaded")
        
        # Extract
        try:
            extract_zip(zip_path, visdrone_dir)
        except Exception as e:
            print(f"✗ Extraction failed: {e}")
            return False
    
    print("\n✓ VisDrone2019-DET ready")
    return True


def download_coco():
    """Download COCO 2017 train dataset."""
    print("\n" + "="*70)
    print("DOWNLOADING COCO 2017")
    print("="*70)
    
    coco_dir = DATA_DIR / "coco"
    coco_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = {
        "train_images": {
            "url": "http://images.cocodataset.org/zips/train2017.zip",
            "filename": "train2017.zip",
            "size_mb": 18000,
            "extract_check": "train2017"
        },
        "annotations": {
            "url": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            "filename": "annotations_trainval2017.zip",
            "size_mb": 250,
            "extract_check": "annotations"
        }
    }
    
    for name, info in datasets.items():
        zip_path = coco_dir / info["filename"]
        extract_check = coco_dir / info["extract_check"]
        
        # Check if already extracted
        if extract_check.exists():
            if name == "train_images":
                img_count = len(list(extract_check.glob("*.jpg")))
                if img_count > 0:
                    print(f"✓ {name} already exists ({img_count} images)")
                    continue
            else:
                print(f"✓ {name} already exists ({extract_check})")
                continue
        
        # Download if not exists
        if not zip_path.exists():
            print(f"\nDownloading {name} (~{info['size_mb']} MB)...")
            print(f"⚠ This is a large file, may take 30-60 minutes")
            try:
                download_url(info["url"], zip_path)
                print(f"✓ Downloaded: {zip_path}")
            except Exception as e:
                print(f"✗ Download failed: {e}")
                print(f"  Manual download: {info['url']}")
                return False
        else:
            print(f"✓ {zip_path.name} already downloaded")
        
        # Extract
        try:
            extract_zip(zip_path, coco_dir)
        except Exception as e:
            print(f"✗ Extraction failed: {e}")
            return False
    
    print("\n✓ COCO 2017 ready")
    return True


def verify_datasets():
    """Verify downloaded datasets."""
    print("\n" + "="*70)
    print("VERIFYING DATASETS")
    print("="*70)
    
    issues = []
    
    # Check VisDrone
    visdrone_train = DATA_DIR / "visdrone" / "VisDrone2019-DET-train"
    visdrone_val = DATA_DIR / "visdrone" / "VisDrone2019-DET-val"
    
    if not visdrone_train.exists():
        issues.append("VisDrone train directory not found")
    else:
        train_imgs = len(list((visdrone_train / "images").glob("*.jpg")))
        print(f"✓ VisDrone train: {train_imgs} images")
        if train_imgs < 6000:
            issues.append(f"VisDrone train incomplete: {train_imgs} < 6471")
    
    if not visdrone_val.exists():
        issues.append("VisDrone val directory not found")
    else:
        val_imgs = len(list((visdrone_val / "images").glob("*.jpg")))
        print(f"✓ VisDrone val: {val_imgs} images")
        if val_imgs < 500:
            issues.append(f"VisDrone val incomplete: {val_imgs} < 548")
    
    # Check COCO
    coco_train = DATA_DIR / "coco" / "train2017"
    coco_ann = DATA_DIR / "coco" / "annotations" / "instances_train2017.json"
    
    if not coco_train.exists():
        issues.append("COCO train2017 directory not found")
    else:
        coco_imgs = len(list(coco_train.glob("*.jpg")))
        print(f"✓ COCO train: {coco_imgs} images")
        if coco_imgs < 100000:
            issues.append(f"COCO train incomplete: {coco_imgs} < 118287")
    
    if not coco_ann.exists():
        issues.append("COCO annotations not found")
    else:
        print(f"✓ COCO annotations: {coco_ann.name}")
    
    if issues:
        print("\n✗ Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("\n✓ All datasets verified")
        return True


def main():
    print("⚠ NOTE: VisDrone files are hosted on Google Drive")
    print("If automatic download fails, manual download links will be provided")
    print("\n" + "="*70)
    print("DATASET DOWNLOAD: VISDRONE + COCO")
    print("="*70)
    print(f"Target directory: {DATA_DIR}")
    print("Total download size: ~21 GB")
    print("Estimated time: 1-2 hours (depends on connection)")
    print("="*70)
    
    # Create data directory
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Download VisDrone
    visdrone_success = download_visdrone()
    
    # Download COCO
    coco_success = download_coco()
    
    # Verify
    if visdrone_success and coco_success:
        verify_success = verify_datasets()
        
        if verify_success:
            print("\n" + "="*70)
            print("DOWNLOAD COMPLETE")
            print("="*70)
            print("\nNext steps:")
            print("  1. Run: python scripts/prep_data.py")
            print("  2. Run: python scripts/verify_dataset.py")
            print("  3. Start training: python scripts/train.py --cfg configs/train.yaml")
            return 0
        else:
            print("\n✗ Verification failed")
            return 1
    else:
        print("\n✗ Download incomplete")
        return 1


if __name__ == "__main__":
    sys.exit(main())
