"""
Visualization Utilities

Tools for visualizing annotations and analyzing dataset quality.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np


def visualize_annotation(
    image_path: str,
    annotation_path: str,
    output_path: str = None,
    show: bool = True
):
    """
    Visualize bounding boxes on image.

    Args:
        image_path: Path to image
        annotation_path: Path to annotation JSON
        output_path: Path to save visualization (optional)
        show: Whether to display image
    """
    # Load image
    image = Image.open(image_path)
    img_array = np.array(image)

    # Load annotation
    with open(annotation_path, 'r') as f:
        annotation = json.load(f)

    # Create figure
    fig, ax = plt.subplots(1, figsize=(12, 12))
    ax.imshow(img_array)

    # Draw bounding boxes
    h, w = img_array.shape[:2]

    for detection in annotation['detections']:
        box_xyxy = detection['box_xyxy']  # [x1, y1, x2, y2] in pixels
        class_name = detection['class_name']
        confidence = detection['confidence']

        x1, y1, x2, y2 = box_xyxy
        width = x2 - x1
        height = y2 - y1

        # Color based on confidence
        if confidence > 0.7:
            color = 'green'
        elif confidence > 0.5:
            color = 'yellow'
        else:
            color = 'red'

        # Draw rectangle
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2,
            edgecolor=color,
            facecolor='none'
        )
        ax.add_patch(rect)

        # Add label
        label = f"{class_name} ({confidence:.2f})"
        ax.text(
            x1, y1 - 5,
            label,
            color='white',
            fontsize=10,
            bbox=dict(facecolor=color, alpha=0.7)
        )

    ax.axis('off')
    ax.set_title(f"Image: {Path(image_path).name}\nDetections: {len(annotation['detections'])}")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close()


def visualize_random_samples(
    image_dir: str,
    annotation_dir: str,
    output_dir: str,
    num_samples: int = 10
):
    """
    Visualize random sample of annotated images.

    Args:
        image_dir: Directory containing images
        annotation_dir: Directory containing annotations
        output_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
    """
    image_dir = Path(image_dir)
    annotation_dir = Path(annotation_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get all annotation files
    annotation_files = list(annotation_dir.glob("*.json"))

    if len(annotation_files) == 0:
        print("No annotations found")
        return

    # Sample random annotations
    samples = random.sample(annotation_files, min(num_samples, len(annotation_files)))

    print(f"Visualizing {len(samples)} random samples...")

    for ann_file in samples:
        image_id = ann_file.stem
        image_path = image_dir / f"{image_id}.png"

        if not image_path.exists():
            image_path = image_dir / f"{image_id}.jpg"

        if image_path.exists():
            output_path = output_dir / f"vis_{image_id}.png"
            visualize_annotation(
                str(image_path),
                str(ann_file),
                str(output_path),
                show=False
            )

    print(f"✓ Saved visualizations to: {output_dir}")


def plot_class_distribution(
    annotation_dir: str,
    output_path: str = None,
    show: bool = True
):
    """
    Plot class distribution across dataset.

    Args:
        annotation_dir: Directory containing annotations
        output_path: Path to save plot (optional)
        show: Whether to display plot
    """
    annotation_dir = Path(annotation_dir)

    # Count classes
    class_counts = {}

    for ann_file in annotation_dir.glob("*.json"):
        with open(ann_file, 'r') as f:
            annotation = json.load(f)

        for detection in annotation['detections']:
            class_name = detection['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

    # Sort by count
    classes = list(class_counts.keys())
    counts = [class_counts[c] for c in classes]

    # Sort
    sorted_data = sorted(zip(classes, counts), key=lambda x: -x[1])
    classes, counts = zip(*sorted_data)

    # Plot
    fig, ax = plt.subplots(1, figsize=(12, 6))
    ax.bar(range(len(classes)), counts, color='steelblue')
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_xlabel('Class')
    ax.set_ylabel('Number of Instances')
    ax.set_title('Class Distribution in Dataset')
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, count in enumerate(counts):
        ax.text(i, count + max(counts)*0.01, str(count), ha='center', va='bottom')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved class distribution plot to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_confidence_distribution(
    annotation_dir: str,
    output_path: str = None,
    show: bool = True
):
    """
    Plot confidence score distribution.

    Args:
        annotation_dir: Directory containing annotations
        output_path: Path to save plot (optional)
        show: Whether to display plot
    """
    annotation_dir = Path(annotation_dir)

    # Collect confidence scores
    confidences = []

    for ann_file in annotation_dir.glob("*.json"):
        with open(ann_file, 'r') as f:
            annotation = json.load(f)

        for detection in annotation['detections']:
            confidences.append(detection['confidence'])

    # Plot histogram
    fig, ax = plt.subplots(1, figsize=(10, 6))
    ax.hist(confidences, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Confidence Score Distribution (n={len(confidences)})')
    ax.axvline(0.5, color='red', linestyle='--', label='Threshold: 0.5')
    ax.axvline(0.7, color='green', linestyle='--', label='Threshold: 0.7')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved confidence distribution plot to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close()


def create_dataset_report(
    image_dir: str,
    annotation_dir: str,
    output_dir: str
):
    """
    Create comprehensive dataset visualization report.

    Args:
        image_dir: Directory containing images
        annotation_dir: Directory containing annotations
        output_dir: Directory to save report
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"CREATING DATASET REPORT")
    print(f"{'='*80}\n")

    # 1. Class distribution
    print("Generating class distribution plot...")
    plot_class_distribution(
        annotation_dir,
        output_path=str(output_dir / "class_distribution.png"),
        show=False
    )

    # 2. Confidence distribution
    print("Generating confidence distribution plot...")
    plot_confidence_distribution(
        annotation_dir,
        output_path=str(output_dir / "confidence_distribution.png"),
        show=False
    )

    # 3. Random samples
    print("Generating sample visualizations...")
    visualize_random_samples(
        image_dir,
        annotation_dir,
        output_dir / "samples",
        num_samples=20
    )

    print(f"\n✓ Dataset report created at: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize dataset annotations")
    parser.add_argument('--image-dir', type=str, required=True, help='Image directory')
    parser.add_argument('--annotation-dir', type=str, required=True, help='Annotation directory')
    parser.add_argument('--output-dir', type=str, required=True, help='Output directory')
    parser.add_argument('--mode', type=str, default='report',
                       choices=['report', 'class-dist', 'conf-dist', 'samples'],
                       help='Visualization mode')

    args = parser.parse_args()

    if args.mode == 'report':
        create_dataset_report(args.image_dir, args.annotation_dir, args.output_dir)
    elif args.mode == 'class-dist':
        plot_class_distribution(args.annotation_dir, show=True)
    elif args.mode == 'conf-dist':
        plot_confidence_distribution(args.annotation_dir, show=True)
    elif args.mode == 'samples':
        visualize_random_samples(args.image_dir, args.annotation_dir, args.output_dir)
