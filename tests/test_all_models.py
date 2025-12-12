"""Test all model YAMLs in models/ directory sequentially."""
import sys
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
TEST_SCRIPT = ROOT / "tests" / "full_model_forward_test.py"


def test_model(yaml_path):
    """Run forward test on a single model YAML."""
    print(f"\n{'='*70}")
    print(f"Testing: {yaml_path.name}")
    print('='*70)
    
    try:
        result = subprocess.run(
            [sys.executable, str(TEST_SCRIPT), "--model", str(yaml_path)],
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0:
            print(result.stdout)
            return {"model": yaml_path.name, "status": "PASS", "output": result.stdout}
        else:
            print(result.stdout)
            print(result.stderr)
            return {"model": yaml_path.name, "status": "FAIL", "error": result.stderr}
    
    except subprocess.TimeoutExpired:
        return {"model": yaml_path.name, "status": "TIMEOUT", "error": "Test exceeded 120s"}
    except Exception as e:
        return {"model": yaml_path.name, "status": "ERROR", "error": str(e)}


def main():
    if not MODELS_DIR.exists():
        print(f"Error: Models directory not found: {MODELS_DIR}")
        return 1
    
    # Find all YAML files in models/
    yaml_files = sorted(MODELS_DIR.glob("*.yaml"))
    
    if not yaml_files:
        print(f"No YAML files found in {MODELS_DIR}")
        return 1
    
    print(f"\n{'#'*70}")
    print(f"# HIERMAMBA-YOLO MODEL VALIDATION SUITE")
    print(f"# Testing {len(yaml_files)} model(s)")
    print(f"{'#'*70}\n")
    
    results = []
    for yaml_path in yaml_files:
        result = test_model(yaml_path)
        results.append(result)
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] in ["ERROR", "TIMEOUT"])
    
    for result in results:
        status_symbol = "✓" if result["status"] == "PASS" else "✗"
        print(f"{status_symbol} {result['model']:40s} {result['status']}")
        if result["status"] != "PASS" and "error" in result:
            print(f"  Error: {result['error'][:100]}")
    
    print(f"\n{passed}/{len(results)} models passed")
    
    if failed + errors > 0:
        print(f"\n✗ {failed + errors} model(s) failed validation")
        return 1
    else:
        print("\n✓ All models passed validation!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
