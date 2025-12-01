"""
YOLO Format Converter

Converts auto-generated annotations to YOLO format for training.
"""

import os
import json
import shutil
import yaml
from pathlib import Path
from typing import List, Dict, Any, Tuple
import random


class YOLOConverter:
    """Converter for YOLO format annotations."""

    def __init__(self, config_path: str):
        """
        Initialize YOLO converter.

        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Import classes
        import sys
        project_root = Path(config_path).parent.parent
        sys.path.insert(0, str(project_root))
        from classes import FRIDGE_CLASSES
        self.classes = FRIDGE_CLASSES

        # Paths
        self.annotation_dir = Path(self.config['labeling']['output_dir'])
        self.image_dir = Path(self.config['generation']['output_dir'])
        self.output_dir = Path(self.config['yolo']['output_dir'])

        # Splits
        self.train_split = self.config['dataset']['train_split']
        self.val_split = self.config['dataset']['val_split']
        self.test_split = self.config['dataset']['test_split']

        # Class mapping
        self.class_to_id = {cls: idx for idx, cls in enumerate(self.classes)}

    def convert_box_to_yolo(
        self,
        box: List[float],
        img_width: int,
        img_height: int
    ) -> Tuple[float, float, float, float]:
        """
        Convert bounding box to YOLO format.

        Args:
            box: Box in [cx, cy, w, h] normalized format (from Grounding DINO)
            img_width: Image width
            img_height: Image height

        Returns:
            YOLO format box [x_center, y_center, width, height] (all normalized)
        """
        # Grounding DINO already outputs in cxcywh normalized format
        cx, cy, w, h = box

        # Ensure values are in [0, 1]
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        return cx, cy, w, h

    def convert_annotation(self, annotation_path: str, output_path: str) -> int:
        """
        Convert single annotation file to YOLO format.

        Args:
            annotation_path: Path to annotation JSON
            output_path: Path to output YOLO txt file

        Returns:
            Number of objects in annotation
        """
        with open(annotation_path, 'r') as f:
            annotation = json.load(f)

        # Get image dimensions (assume from config or load image)
        expected_resolution = self.config['quality'].get('expected_resolution', [1024, 1024])
        img_width, img_height = expected_resolution

        yolo_lines = []

        for detection in annotation['detections']:
            class_name = detection['class_name']
            if class_name not in self.class_to_id:
                continue  # Skip unknown classes

            class_id = self.class_to_id[class_name]
            box = detection['box']  # [cx, cy, w, h] normalized

            # Convert to YOLO format
            cx, cy, w, h = self.convert_box_to_yolo(box, img_width, img_height)

            # YOLO format: class_id x_center y_center width height
            yolo_line = f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
            yolo_lines.append(yolo_line)

        # Write YOLO annotation file
        with open(output_path, 'w') as f:
            f.writelines(yolo_lines)

        return len(yolo_lines)

    def split_dataset(self, image_ids: List[str]) -> Dict[str, List[str]]:
        """
        Split dataset into train/val/test sets.

        Args:
            image_ids: List of all image IDs

        Returns:
            Dictionary with 'train', 'val', 'test' splits
        """
        random.shuffle(image_ids)

        n = len(image_ids)
        train_end = int(n * self.train_split)
        val_end = train_end + int(n * self.val_split)

        return {
            'train': image_ids[:train_end],
            'val': image_ids[train_end:val_end],
            'test': image_ids[val_end:]
        }

    def create_yolo_dataset(self):
        """Create complete YOLO dataset with train/val/test splits."""
        print(f"\n{'='*80}")
        print(f"CREATING YOLO DATASET")
        print(f"{'='*80}")

        # Create output directories
        for split in ['train', 'val', 'test']:
            (self.output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

        # Get all annotations
        annotation_files = list(self.annotation_dir.glob("*.json"))
        image_ids = [f.stem for f in annotation_files]

        print(f"Total images: {len(image_ids)}")

        # Split dataset
        splits = self.split_dataset(image_ids)

        print(f"Train: {len(splits['train'])}")
        print(f"Val: {len(splits['val'])}")
        print(f"Test: {len(splits['test'])}")
        print()

        # Process each split
        stats = {'train': 0, 'val': 0, 'test': 0}

        for split_name, split_ids in splits.items():
            print(f"Processing {split_name} split...")

            for image_id in split_ids:
                # Copy image
                image_format = self.config['generation']['image_format']
                src_image = self.image_dir / f"{image_id}.{image_format}"
                dst_image = self.output_dir / split_name / 'images' / f"{image_id}.{image_format}"

                if src_image.exists():
                    shutil.copy(src_image, dst_image)
                else:
                    print(f"Warning: Image not found: {src_image}")
                    continue

                # Convert annotation
                src_annotation = self.annotation_dir / f"{image_id}.json"
                dst_annotation = self.output_dir / split_name / 'labels' / f"{image_id}.txt"

                if src_annotation.exists():
                    num_objects = self.convert_annotation(str(src_annotation), str(dst_annotation))
                    stats[split_name] += num_objects
                else:
                    print(f"Warning: Annotation not found: {src_annotation}")

        print()
        print(f"Objects per split:")
        print(f"  Train: {stats['train']}")
        print(f"  Val: {stats['val']}")
        print(f"  Test: {stats['test']}")

        # Create data.yaml for YOLO training
        self.create_data_yaml()

        print(f"\n✓ YOLO dataset created at: {self.output_dir}")
        print(f"{'='*80}\n")

    def create_data_yaml(self):
        """Create data.yaml file for YOLO training."""
        data_yaml = {
            'path': str(self.output_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(self.classes),
            'names': self.classes
        }

        yaml_path = self.output_dir / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False)

        print(f"✓ Created data.yaml at: {yaml_path}")


def main():
    """Main entry point for YOLO conversion."""
    import argparse

    parser = argparse.ArgumentParser(description="Convert annotations to YOLO format")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )

    args = parser.parse_args()

    converter = YOLOConverter(args.config)
    converter.create_yolo_dataset()


if __name__ == "__main__":
    main()
