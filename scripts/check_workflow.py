#!/usr/bin/env python3
"""
Utility script to inspect ComfyUI workflow and find prompt nodes.

This helps identify which node IDs to use for prompt injection.
"""

import json
import sys
from pathlib import Path


def check_workflow(workflow_path: str):
    """
    Analyze ComfyUI workflow and display node information.

    Args:
        workflow_path: Path to workflow JSON file
    """
    try:
        with open(workflow_path, 'r') as f:
            workflow = json.load(f)
    except FileNotFoundError:
        print(f"Error: Workflow file not found: {workflow_path}")
        print("\nPlease export your ComfyUI workflow:")
        print("1. Open ComfyUI in browser")
        print("2. Enable 'Dev mode Options' in Settings")
        print("3. Click 'Save (API Format)'")
        print("4. Save as config/workflow_api.json")
        return False
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in workflow file: {e}")
        return False

    print(f"\n{'='*80}")
    print(f"COMFYUI WORKFLOW ANALYSIS")
    print(f"{'='*80}\n")

    print(f"Total nodes: {len(workflow)}\n")

    # Find prompt nodes
    prompt_nodes = []
    save_nodes = []
    other_nodes = []

    for node_id, node_data in workflow.items():
        class_type = node_data.get('class_type', 'Unknown')

        if class_type == 'CLIPTextEncode':
            prompt_nodes.append((node_id, node_data))
        elif class_type in ['SaveImage', 'PreviewImage']:
            save_nodes.append((node_id, node_data))
        else:
            other_nodes.append((node_id, class_type))

    # Display prompt nodes
    print("PROMPT NODES (CLIPTextEncode):")
    print("-" * 80)

    if not prompt_nodes:
        print("⚠️  No CLIPTextEncode nodes found!")
        print("    Your workflow might not have text prompts.")
    else:
        for node_id, node_data in prompt_nodes:
            current_text = node_data.get('inputs', {}).get('text', '')
            meta = node_data.get('_meta', {})
            title = meta.get('title', 'Untitled')

            print(f"\nNode ID: {node_id}")
            print(f"  Title: {title}")
            print(f"  Current text: {current_text[:100]}...")

        print(f"\n✓ Found {len(prompt_nodes)} prompt node(s)")
        print(f"\n💡 UPDATE src/generation/comfyui_client.py:")
        print(f"   Around line 156-161, update node IDs to match your workflow")

    # Display save nodes
    print(f"\n\nOUTPUT NODES (SaveImage/PreviewImage):")
    print("-" * 80)

    if not save_nodes:
        print("⚠️  No SaveImage/PreviewImage nodes found!")
        print("    Add a SaveImage node to save generated images.")
    else:
        for node_id, node_data in save_nodes:
            class_type = node_data.get('class_type')
            print(f"\nNode ID: {node_id}")
            print(f"  Type: {class_type}")

        print(f"\n✓ Found {len(save_nodes)} output node(s)")

    # Display other important nodes
    print(f"\n\nOTHER NODES:")
    print("-" * 80)

    # Group by class type
    node_types = {}
    for node_id, class_type in other_nodes:
        if class_type not in node_types:
            node_types[class_type] = []
        node_types[class_type].append(node_id)

    for class_type, node_ids in sorted(node_types.items()):
        print(f"  {class_type}: {len(node_ids)} node(s) (IDs: {', '.join(node_ids)})")

    print(f"\n{'='*80}\n")

    # Recommendations
    print("RECOMMENDATIONS:")
    print("-" * 80)

    if len(prompt_nodes) < 2:
        print("⚠️  Expected 2 prompt nodes (positive and negative)")
        print("   Add a negative prompt node if missing")
    elif len(prompt_nodes) == 2:
        print("✓ Good: Found 2 prompt nodes (likely positive and negative)")
    else:
        print(f"ℹ️  Found {len(prompt_nodes)} prompt nodes")
        print("   Make sure you know which is positive and which is negative")

    if not save_nodes:
        print("\n⚠️  No output nodes found - images won't be saved!")
        print("   Add a SaveImage node to your workflow")
    else:
        print("\n✓ Good: Found output node(s)")

    print("\nNEXT STEPS:")
    print("1. Note the Node IDs of your positive and negative prompt nodes")
    print("2. Update src/generation/comfyui_client.py (lines 156-161)")
    print("3. Test with: python scripts/generate_dataset.py --test")

    print(f"\n{'='*80}\n")

    return True


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Check ComfyUI workflow for prompt nodes"
    )
    parser.add_argument(
        '--workflow',
        type=str,
        default='config/workflow_api.json',
        help='Path to ComfyUI workflow JSON'
    )

    args = parser.parse_args()

    check_workflow(args.workflow)


if __name__ == "__main__":
    main()
