#!/usr/bin/env python3
"""
Main script for visualizing dataset annotations.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.visualization import create_dataset_report

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize dataset")
    parser.add_argument(
        '--image-dir',
        type=str,
        default='data/generated_images',
        help='Image directory'
    )
    parser.add_argument(
        '--annotation-dir',
        type=str,
        default='data/annotations/auto',
        help='Annotation directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/quality_reports/visualizations',
        help='Output directory for visualizations'
    )

    args = parser.parse_args()

    create_dataset_report(
        args.image_dir,
        args.annotation_dir,
        args.output_dir
    )
