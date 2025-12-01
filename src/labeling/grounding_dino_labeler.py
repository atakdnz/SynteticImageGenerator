"""
Grounding DINO Auto-Labeling System

Uses Grounding DINO for zero-shot object detection to automatically label generated images.
Optimized for M1 Max with MPS acceleration.
"""

import os
import sys
import yaml
import json
import torch
from pathlib import Path
from typing import List, Dict, Any, Tuple
from PIL import Image
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

try:
    # These will be available after user installs dependencies
    from groundingdino.util.inference import load_model, load_image, predict
    from groundingdino.util import box_ops
    GROUNDING_DINO_AVAILABLE = True
except ImportError:
    GROUNDING_DINO_AVAILABLE = False
    print("Warning: Grounding DINO not installed. Install when internet available.")

from src.utils.metadata_manager import MetadataManager
from classes import FRIDGE_CLASSES, CLASS_TO_PROMPT


class GroundingDINOLabeler:
    """Auto-labeling system using Grounding DINO."""

    def __init__(self, config_path: str):
        """
        Initialize Grounding DINO labeler.

        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Device setup for M1 Max
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using MPS (Metal Performance Shaders) for M1 Max acceleration")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using CUDA")
        else:
            self.device = torch.device("cpu")
            print("Using CPU (slower)")

        # Labeling configuration
        self.confidence_threshold = self.config['labeling']['confidence_threshold']
        self.batch_size = self.config['labeling']['batch_size']
        self.output_dir = Path(self.config['labeling']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Metadata manager
        self.metadata_manager = MetadataManager(
            self.config['generation']['metadata_dir']
        )

        # Image directory
        self.image_dir = Path(self.config['generation']['output_dir'])

        # Model (loaded on demand)
        self.model = None

        # Class mappings
        self.class_to_id = {cls: idx for idx, cls in enumerate(FRIDGE_CLASSES)}
        self.id_to_class = {idx: cls for cls, idx in self.class_to_id.items()}

        # Statistics
        self.stats = {
            'total_images': 0,
            'total_detections': 0,
            'detections_per_class': {cls: 0 for cls in FRIDGE_CLASSES},
            'low_confidence_images': [],
            'metadata_mismatches': [],
            'failed_images': []
        }

    def load_model(self, model_config_path: str = None, model_checkpoint_path: str = None):
        """
        Load Grounding DINO model.

        Args:
            model_config_path: Path to model config (optional)
            model_checkpoint_path: Path to model checkpoint (optional)
        """
        if not GROUNDING_DINO_AVAILABLE:
            raise ImportError(
                "Grounding DINO not installed. "
                "Install with: pip install groundingdino-py"
            )

        print("Loading Grounding DINO model...")

        # Default paths (user can override)
        if model_config_path is None:
            model_config_path = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
        if model_checkpoint_path is None:
            model_checkpoint_path = "weights/groundingdino_swint_ogc.pth"

        self.model = load_model(model_config_path, model_checkpoint_path, device=self.device)
        print("✓ Model loaded successfully")

    def detect_objects(
        self,
        image_path: str,
        text_prompts: List[str],
        box_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """
        Detect objects in image using text prompts.

        Args:
            image_path: Path to image
            text_prompts: List of text prompts (e.g., ["milk carton", "eggs carton"])
            box_threshold: Confidence threshold (default: from config)

        Returns:
            List of detections with boxes, labels, and confidence scores
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        box_threshold = box_threshold or self.confidence_threshold

        # Create combined prompt
        # Grounding DINO uses "." as separator
        combined_prompt = " . ".join(text_prompts) + " ."

        # Load image
        image_source, image = load_image(image_path)

        # Predict
        boxes, logits, phrases = predict(
            model=self.model,
            image=image,
            caption=combined_prompt,
            box_threshold=box_threshold,
            text_threshold=0.25,
            device=self.device
        )

        # Convert to list of detections
        detections = []
        h, w, _ = image_source.shape

        for box, logit, phrase in zip(boxes, logits, phrases):
            # Convert box from cxcywh to xyxy
            box_xyxy = box_ops.box_cxcywh_to_xyxy(box) * torch.tensor([w, h, w, h])

            # Map phrase to class name
            class_name = self._map_phrase_to_class(phrase, text_prompts)

            detection = {
                'box': box.cpu().numpy().tolist(),  # cxcywh normalized
                'box_xyxy': box_xyxy.cpu().numpy().tolist(),  # xyxy pixels
                'confidence': float(logit),
                'phrase': phrase,
                'class_name': class_name,
                'class_id': self.class_to_id.get(class_name, -1)
            }
            detections.append(detection)

        return detections

    def _map_phrase_to_class(self, phrase: str, text_prompts: List[str]) -> str:
        """
        Map detected phrase to class name.

        Args:
            phrase: Detected phrase
            text_prompts: Original text prompts

        Returns:
            Class name
        """
        phrase_lower = phrase.lower().strip()

        # Try exact match first
        for class_name, prompt_text in CLASS_TO_PROMPT.items():
            if phrase_lower == prompt_text.lower():
                return class_name

        # Try partial match
        for class_name, prompt_text in CLASS_TO_PROMPT.items():
            if phrase_lower in prompt_text.lower() or prompt_text.lower() in phrase_lower:
                return class_name

        # Fallback: return phrase as-is
        return phrase

    def label_single_image(self, image_id: str) -> Dict[str, Any]:
        """
        Auto-label a single image.

        Args:
            image_id: Image ID

        Returns:
            Annotation dictionary
        """
        # Load metadata
        try:
            metadata = self.metadata_manager.load_metadata(image_id)
        except FileNotFoundError:
            self.stats['failed_images'].append(image_id)
            return None

        # Get expected items from metadata
        expected_classes = metadata.get('items', [])
        expected_prompts = [CLASS_TO_PROMPT[cls] for cls in expected_classes]

        # Image path
        image_format = self.config['generation']['image_format']
        image_path = self.image_dir / f"{image_id}.{image_format}"

        if not image_path.exists():
            self.stats['failed_images'].append(image_id)
            return None

        # Detect objects
        try:
            detections = self.detect_objects(str(image_path), expected_prompts)
        except Exception as e:
            print(f"Detection failed for {image_id}: {e}")
            self.stats['failed_images'].append(image_id)
            return None

        # Update statistics
        self.stats['total_images'] += 1
        self.stats['total_detections'] += len(detections)

        for det in detections:
            class_name = det['class_name']
            if class_name in self.stats['detections_per_class']:
                self.stats['detections_per_class'][class_name] += 1

        # Check for low confidence
        low_confidence = any(det['confidence'] < 0.5 for det in detections)
        if low_confidence:
            self.stats['low_confidence_images'].append(image_id)

        # Check metadata consistency
        detected_classes = set(det['class_name'] for det in detections)
        expected_classes_set = set(expected_classes)
        missing_items = expected_classes_set - detected_classes

        max_missing = self.config['labeling'].get('max_missing_items', 2)
        if len(missing_items) > max_missing:
            self.stats['metadata_mismatches'].append({
                'image_id': image_id,
                'expected': list(expected_classes_set),
                'detected': list(detected_classes),
                'missing': list(missing_items)
            })

        # Create annotation
        annotation = {
            'image_id': image_id,
            'image_path': str(image_path),
            'detections': detections,
            'num_detections': len(detections),
            'metadata': metadata,
            'low_confidence': low_confidence,
            'metadata_mismatch': len(missing_items) > max_missing
        }

        # Save annotation
        annotation_path = self.output_dir / f"{image_id}.json"
        with open(annotation_path, 'w') as f:
            json.dump(annotation, f, indent=2)

        return annotation

    def label_batch(self, image_ids: List[str] = None):
        """
        Auto-label a batch of images.

        Args:
            image_ids: List of image IDs (default: all images with metadata)
        """
        # Load model
        if self.model is None:
            self.load_model()

        # Get image IDs
        if image_ids is None:
            all_metadata = self.metadata_manager.load_all_metadata()
            image_ids = [m['image_id'] for m in all_metadata]

        print(f"\n{'='*80}")
        print(f"AUTO-LABELING WITH GROUNDING DINO")
        print(f"{'='*80}")
        print(f"Total images: {len(image_ids)}")
        print(f"Device: {self.device}")
        print(f"Confidence threshold: {self.confidence_threshold}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n")

        # Label images with progress bar
        for image_id in tqdm(image_ids, desc="Labeling images"):
            self.label_single_image(image_id)

        # Print summary
        self.print_summary()

        # Save quality report
        self.save_quality_report()

    def print_summary(self):
        """Print labeling summary statistics."""
        print(f"\n{'='*80}")
        print(f"AUTO-LABELING SUMMARY")
        print(f"{'='*80}")
        print(f"Total images processed: {self.stats['total_images']}")
        print(f"Total detections: {self.stats['total_detections']}")
        print(f"Average detections per image: {self.stats['total_detections'] / max(self.stats['total_images'], 1):.2f}")
        print(f"\nLow confidence images: {len(self.stats['low_confidence_images'])}")
        print(f"Metadata mismatches: {len(self.stats['metadata_mismatches'])}")
        print(f"Failed images: {len(self.stats['failed_images'])}")

        print(f"\nDetections per class:")
        for class_name, count in sorted(self.stats['detections_per_class'].items(), key=lambda x: -x[1]):
            print(f"  {class_name}: {count}")

        print(f"{'='*80}\n")

    def save_quality_report(self):
        """Save quality report to file."""
        report_dir = Path(self.config['quality']['report_dir'])
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / "auto_labeling_report.json"

        report = {
            'stats': self.stats,
            'config': {
                'confidence_threshold': self.confidence_threshold,
                'device': str(self.device)
            }
        }

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"Quality report saved to: {report_path}")


def main():
    """Main entry point for auto-labeling."""
    import argparse

    parser = argparse.ArgumentParser(description="Auto-label fridge images with Grounding DINO")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--model-config',
        type=str,
        help='Path to Grounding DINO model config'
    )
    parser.add_argument(
        '--model-checkpoint',
        type=str,
        help='Path to Grounding DINO model checkpoint'
    )

    args = parser.parse_args()

    if not GROUNDING_DINO_AVAILABLE:
        print("Error: Grounding DINO not installed.")
        print("Install with: pip install groundingdino-py")
        sys.exit(1)

    # Initialize labeler
    labeler = GroundingDINOLabeler(args.config)

    # Load model
    labeler.load_model(
        model_config_path=args.model_config,
        model_checkpoint_path=args.model_checkpoint
    )

    # Label all images
    labeler.label_batch()


if __name__ == "__main__":
    main()
