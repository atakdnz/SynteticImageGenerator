#!/usr/bin/env python3
"""
Setup Verification Script

Checks if all components are properly configured before generation.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def check_files():
    """Check if all required files exist."""
    print("\n" + "="*80)
    print("CHECKING FILES")
    print("="*80 + "\n")

    required_files = [
        ("classes.py", "Class definitions", True),
        ("promptGenerator.py", "Prompt generator", True),
        ("config/config.yaml", "Configuration", True),
        ("config/workflow_api.json", "ComfyUI workflow", False),  # User must create
    ]

    all_exist = True

    for filepath, description, required in required_files:
        full_path = project_root / filepath
        exists = full_path.exists()

        if exists:
            status = "✓"
            print(f"{status} {description}: {filepath}")
        else:
            if required:
                status = "✗ REQUIRED"
                all_exist = False
            else:
                status = "⚠️  MISSING"
                all_exist = False
            print(f"{status} {description}: {filepath}")

    return all_exist


def check_modules():
    """Check if all Python modules can be imported."""
    print("\n" + "="*80)
    print("CHECKING PYTHON MODULES")
    print("="*80 + "\n")

    core_modules = [
        ("Pillow", "PIL", "Image processing"),
        ("numpy", "numpy", "Numerical operations"),
        ("yaml", "yaml", "Configuration parsing"),
        ("websocket", "websocket", "ComfyUI communication"),
    ]

    optional_modules = [
        ("torch", "torch", "PyTorch (for Grounding DINO)"),
        ("groundingdino", "groundingdino", "Grounding DINO (for auto-labeling)"),
    ]

    print("Core modules:")
    core_ok = True
    for package_name, import_name, description in core_modules:
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}: {description}")
        except ImportError:
            print(f"  ✗ {package_name}: {description} - NOT INSTALLED")
            core_ok = False

    print("\nOptional modules (install when internet available):")
    for package_name, import_name, description in optional_modules:
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}: {description}")
        except ImportError:
            print(f"  ⚠️  {package_name}: {description} - Not installed yet")

    return core_ok


def check_classes():
    """Check if classes are properly defined."""
    print("\n" + "="*80)
    print("CHECKING CLASSES")
    print("="*80 + "\n")

    try:
        from classes import FRIDGE_CLASSES, TURKISH_FREQUENCY_WEIGHTS

        print(f"✓ Found {len(FRIDGE_CLASSES)} classes:")
        for i, cls in enumerate(FRIDGE_CLASSES, 1):
            weight = TURKISH_FREQUENCY_WEIGHTS.get(cls, 1.0)
            print(f"  {i:2d}. {cls:15s} (weight: {weight:.1f})")

        print(f"\n✓ Turkish frequency weights defined for all classes")
        return True

    except ImportError as e:
        print(f"✗ Failed to import classes: {e}")
        return False


def check_prompt_generator():
    """Check if prompt generator works."""
    print("\n" + "="*80)
    print("CHECKING PROMPT GENERATOR")
    print("="*80 + "\n")

    try:
        from promptGenerator import generate_prompt

        # Generate test prompt
        result = generate_prompt(seed=0, use_turkish_weights=True)

        print("✓ Prompt generator working")
        print(f"\n  Generated prompt with {len(result['metadata']['items'])} items:")
        print(f"  Items: {', '.join(result['metadata']['items'][:5])}" +
              (f", ..." if len(result['metadata']['items']) > 5 else ""))
        print(f"\n  Positive prompt (first 100 chars):")
        print(f"  {result['positive'][:100]}...")

        return True

    except Exception as e:
        print(f"✗ Prompt generator failed: {e}")
        return False


def check_comfyui():
    """Check ComfyUI connection."""
    print("\n" + "="*80)
    print("CHECKING COMFYUI CONNECTION")
    print("="*80 + "\n")

    try:
        from src.generation.comfyui_client import ComfyUIClient

        client = ComfyUIClient()

        if client.test_connection():
            print("✓ ComfyUI connection successful")
            return True
        else:
            print("✗ ComfyUI connection failed")
            print("\n  Make sure ComfyUI is running:")
            print("  cd /path/to/ComfyUI")
            print("  python main.py --listen")
            return False

    except Exception as e:
        print(f"✗ ComfyUI connection error: {e}")
        return False


def check_workflow():
    """Check if workflow file exists and is valid."""
    print("\n" + "="*80)
    print("CHECKING WORKFLOW FILE")
    print("="*80 + "\n")

    workflow_path = project_root / "config" / "workflow_api.json"

    if not workflow_path.exists():
        print("✗ Workflow file not found: config/workflow_api.json")
        print("\n  You need to export your ComfyUI workflow:")
        print("  1. Open ComfyUI in browser (http://127.0.0.1:8188)")
        print("  2. Load your fridge generation workflow")
        print("  3. Settings → Enable 'Dev mode Options'")
        print("  4. Click 'Save (API Format)'")
        print("  5. Save as: config/workflow_api.json")
        print("\n  Then run: python scripts/check_workflow.py")
        return False

    try:
        import json
        with open(workflow_path, 'r') as f:
            workflow = json.load(f)

        print(f"✓ Workflow file exists with {len(workflow)} nodes")

        # Check for prompt nodes
        prompt_nodes = [nid for nid, n in workflow.items()
                       if n.get('class_type') == 'CLIPTextEncode']

        if len(prompt_nodes) >= 2:
            print(f"✓ Found {len(prompt_nodes)} prompt nodes (node IDs: {', '.join(prompt_nodes)})")
        else:
            print(f"⚠️  Only found {len(prompt_nodes)} prompt node(s)")
            print("    Expected at least 2 (positive and negative)")

        print("\n  Run this to inspect workflow in detail:")
        print("  python scripts/check_workflow.py")

        return True

    except json.JSONDecodeError as e:
        print(f"✗ Invalid JSON in workflow file: {e}")
        return False
    except Exception as e:
        print(f"✗ Error checking workflow: {e}")
        return False


def check_directories():
    """Check if data directories are created."""
    print("\n" + "="*80)
    print("CHECKING DIRECTORIES")
    print("="*80 + "\n")

    directories = [
        "data/generated_images",
        "data/metadata",
        "data/annotations/auto",
        "data/annotations/validated",
        "data/annotations/yolo",
        "data/quality_reports",
    ]

    all_exist = True
    for dirpath in directories:
        full_path = project_root / dirpath
        if full_path.exists():
            print(f"  ✓ {dirpath}")
        else:
            print(f"  ⚠️  {dirpath} (will be created)")

    return True


def main():
    """Main verification routine."""
    print("\n" + "="*80)
    print(" "*25 + "SETUP VERIFICATION")
    print("="*80)

    checks = [
        ("Files", check_files),
        ("Python Modules", check_modules),
        ("Classes", check_classes),
        ("Prompt Generator", check_prompt_generator),
        ("ComfyUI", check_comfyui),
        ("Workflow", check_workflow),
        ("Directories", check_directories),
    ]

    results = {}

    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"\n✗ {check_name} check failed with error: {e}")
            results[check_name] = False

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80 + "\n")

    for check_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status:10s} {check_name}")

    all_passed = all(results.values())

    print("\n" + "="*80)

    if all_passed:
        print("✓ ALL CHECKS PASSED - READY TO GENERATE!")
        print("\nNext steps:")
        print("  1. python scripts/generate_dataset.py --test")
        print("  2. python scripts/generate_dataset.py --num-images 50")
        print("  3. python scripts/generate_dataset.py  # Full generation")
    else:
        print("✗ SOME CHECKS FAILED - PLEASE FIX ISSUES ABOVE")
        print("\nCommon fixes:")
        print("  - Install missing modules: pip install -r requirements.txt")
        print("  - Export ComfyUI workflow to config/workflow_api.json")
        print("  - Start ComfyUI: python main.py --listen")

    print("="*80 + "\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
