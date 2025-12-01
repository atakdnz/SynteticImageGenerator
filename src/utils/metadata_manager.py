"""
Metadata Management Utilities

Handles saving and loading metadata for generated images.
"""

import json
import os
from typing import Dict, Any, List
from pathlib import Path


class MetadataManager:
    """Manager for image metadata."""

    def __init__(self, metadata_dir: str):
        """
        Initialize metadata manager.

        Args:
            metadata_dir: Directory to store metadata files
        """
        self.metadata_dir = Path(metadata_dir)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def save_metadata(self, image_id: str, metadata: Dict[str, Any]) -> str:
        """
        Save metadata for an image.

        Args:
            image_id: Unique image identifier
            metadata: Metadata dictionary

        Returns:
            Path to saved metadata file
        """
        filepath = self.metadata_dir / f"{image_id}.json"

        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2)

        return str(filepath)

    def load_metadata(self, image_id: str) -> Dict[str, Any]:
        """
        Load metadata for an image.

        Args:
            image_id: Unique image identifier

        Returns:
            Metadata dictionary

        Raises:
            FileNotFoundError: If metadata file doesn't exist
        """
        filepath = self.metadata_dir / f"{image_id}.json"

        if not filepath.exists():
            raise FileNotFoundError(f"Metadata file not found: {filepath}")

        with open(filepath, 'r') as f:
            return json.load(f)

    def load_all_metadata(self) -> List[Dict[str, Any]]:
        """
        Load all metadata files.

        Returns:
            List of metadata dictionaries
        """
        metadata_list = []

        for filepath in self.metadata_dir.glob("*.json"):
            with open(filepath, 'r') as f:
                data = json.load(f)
                data['image_id'] = filepath.stem
                metadata_list.append(data)

        return metadata_list

    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get distribution of classes across all metadata.

        Returns:
            Dictionary mapping class names to counts
        """
        class_counts = {}

        for metadata in self.load_all_metadata():
            items = metadata.get('items', [])
            for item in items:
                class_counts[item] = class_counts.get(item, 0) + 1

        return class_counts

    def get_metadata_count(self) -> int:
        """
        Get total number of metadata files.

        Returns:
            Count of metadata files
        """
        return len(list(self.metadata_dir.glob("*.json")))

    def find_by_class(self, class_name: str) -> List[str]:
        """
        Find all image IDs containing a specific class.

        Args:
            class_name: Class name to search for

        Returns:
            List of image IDs
        """
        image_ids = []

        for metadata in self.load_all_metadata():
            items = metadata.get('items', [])
            if class_name in items:
                image_ids.append(metadata['image_id'])

        return image_ids


if __name__ == "__main__":
    # Test metadata manager
    manager = MetadataManager("data/metadata")

    # Test save
    test_metadata = {
        "prompt": "test prompt",
        "items": ["milk", "eggs", "cheese"],
        "seed": 42
    }

    filepath = manager.save_metadata("test_image", test_metadata)
    print(f"Saved metadata to: {filepath}")

    # Test load
    loaded = manager.load_metadata("test_image")
    print(f"Loaded metadata: {loaded}")

    # Test class distribution
    dist = manager.get_class_distribution()
    print(f"Class distribution: {dist}")
