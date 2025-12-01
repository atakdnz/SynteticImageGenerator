"""
Batch Image Generation System

Orchestrates the generation of large datasets using ComfyUI and prompt generator.
"""

import os
import sys
import yaml
import time
from pathlib import Path
from typing import Dict, Any, Optional
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.generation.comfyui_client import ComfyUIClient, load_workflow
from src.utils.metadata_manager import MetadataManager
from promptGenerator import generate_prompt


class BatchGenerator:
    """Manages batch generation of synthetic fridge images."""

    def __init__(self, config_path: str):
        """
        Initialize batch generator.

        Args:
            config_path: Path to configuration YAML file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Initialize components
        self.client = ComfyUIClient(
            host=self.config['comfyui']['host'],
            port=self.config['comfyui']['port']
        )

        self.metadata_manager = MetadataManager(
            self.config['generation']['metadata_dir']
        )

        # Load workflow
        workflow_path = Path(project_root) / self.config['comfyui']['workflow_file']
        self.workflow = load_workflow(str(workflow_path))

        # Create output directory
        self.output_dir = Path(self.config['generation']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Generation settings
        self.total_images = self.config['dataset']['total_images']
        self.seed_start = self.config['generation']['seed_start']
        self.use_turkish_weights = self.config['classes'].get('use_turkish_weights', True)
        self.max_retries = self.config['comfyui']['max_retries']
        self.timeout = self.config['comfyui']['timeout']

        # Statistics
        self.stats = {
            'generated': 0,
            'failed': 0,
            'retries': 0,
            'start_time': None,
            'end_time': None
        }

    def test_setup(self) -> bool:
        """
        Test if everything is set up correctly.

        Returns:
            True if all tests pass
        """
        print("Testing setup...")

        # Test ComfyUI connection
        if not self.client.test_connection():
            print("✗ ComfyUI connection failed")
            return False
        print("✓ ComfyUI connection successful")

        # Test prompt generation
        try:
            test_prompt = generate_prompt(seed=0, use_turkish_weights=self.use_turkish_weights)
            print(f"✓ Prompt generation successful")
            print(f"  Sample items: {test_prompt['metadata']['items'][:3]}...")
        except Exception as e:
            print(f"✗ Prompt generation failed: {e}")
            return False

        # Test directories
        if not self.output_dir.exists():
            print(f"✗ Output directory does not exist: {self.output_dir}")
            return False
        print(f"✓ Output directory exists: {self.output_dir}")

        return True

    def generate_single_image(self, seed: int) -> Optional[str]:
        """
        Generate a single image.

        Args:
            seed: Random seed for generation

        Returns:
            Image ID if successful, None otherwise
        """
        # Generate prompt
        prompt_data = generate_prompt(seed=seed, use_turkish_weights=self.use_turkish_weights)

        # Generate image
        for attempt in range(self.max_retries):
            try:
                image = self.client.generate_image(
                    workflow=self.workflow,
                    positive_prompt=prompt_data['positive'],
                    negative_prompt=prompt_data['negative'],
                    timeout=self.timeout
                )

                if image is None:
                    if attempt < self.max_retries - 1:
                        self.stats['retries'] += 1
                        print(f"  Retry {attempt + 1}/{self.max_retries}")
                        time.sleep(2)
                        continue
                    return None

                # Save image
                image_id = f"fridge_{seed:06d}"
                image_format = self.config['generation']['image_format']
                image_path = self.output_dir / f"{image_id}.{image_format}"
                image.save(image_path)

                # Save metadata
                metadata = {
                    'image_id': image_id,
                    'image_path': str(image_path),
                    'seed': seed,
                    **prompt_data['metadata']
                }
                self.metadata_manager.save_metadata(image_id, metadata)

                self.stats['generated'] += 1
                return image_id

            except Exception as e:
                if attempt < self.max_retries - 1:
                    self.stats['retries'] += 1
                    print(f"  Error: {e}. Retry {attempt + 1}/{self.max_retries}")
                    time.sleep(2)
                else:
                    print(f"  Failed after {self.max_retries} attempts: {e}")
                    self.stats['failed'] += 1
                    return None

        return None

    def generate_batch(self, start_seed: Optional[int] = None, num_images: Optional[int] = None):
        """
        Generate a batch of images.

        Args:
            start_seed: Starting seed (default: from config or auto-detect)
            num_images: Number of images to generate (default: from config)
        """
        # Auto-detect last seed if not specified
        if start_seed is None:
            existing_images = list(self.output_dir.glob("fridge_*.png"))
            if existing_images:
                # Extract seed numbers from filenames
                seeds = []
                for img in existing_images:
                    try:
                        seed_num = int(img.stem.split('_')[1])
                        seeds.append(seed_num)
                    except:
                        pass
                if seeds:
                    start_seed = max(seeds) + 1
                    print(f"Auto-detected last seed: {max(seeds)}, starting from: {start_seed}")
                else:
                    start_seed = self.seed_start
            else:
                start_seed = self.seed_start

        num_images = num_images or self.total_images

        print(f"\n{'='*80}")
        print(f"BATCH GENERATION")
        print(f"{'='*80}")
        print(f"Total images: {num_images}")
        print(f"Start seed: {start_seed}")
        print(f"Output directory: {self.output_dir}")
        print(f"Metadata directory: {self.config['generation']['metadata_dir']}")
        print(f"Turkish weights: {self.use_turkish_weights}")
        print(f"{'='*80}\n")

        # Test setup
        if not self.test_setup():
            print("\n✗ Setup test failed. Please fix issues and try again.")
            return

        print("\nStarting generation...\n")
        self.stats['start_time'] = time.time()

        # Generate images with progress bar
        with tqdm(total=num_images, desc="Generating images") as pbar:
            for i in range(num_images):
                seed = start_seed + i
                image_id = self.generate_single_image(seed)

                if image_id:
                    pbar.set_postfix({
                        'success': self.stats['generated'],
                        'failed': self.stats['failed'],
                        'retries': self.stats['retries']
                    })
                else:
                    pbar.set_postfix({
                        'success': self.stats['generated'],
                        'failed': self.stats['failed'],
                        'retries': self.stats['retries']
                    })

                pbar.update(1)

                # Small delay to avoid overwhelming the server
                time.sleep(0.5)

        self.stats['end_time'] = time.time()
        self.print_summary()

    def print_summary(self):
        """Print generation summary statistics."""
        duration = self.stats['end_time'] - self.stats['start_time']
        avg_time = duration / self.stats['generated'] if self.stats['generated'] > 0 else 0

        print(f"\n{'='*80}")
        print(f"GENERATION SUMMARY")
        print(f"{'='*80}")
        print(f"Total generated: {self.stats['generated']}")
        print(f"Failed: {self.stats['failed']}")
        print(f"Retries: {self.stats['retries']}")
        print(f"Total time: {duration/60:.2f} minutes")
        print(f"Average time per image: {avg_time:.2f} seconds")
        print(f"Output directory: {self.output_dir}")

        # Class distribution
        print(f"\nClass distribution:")
        distribution = self.metadata_manager.get_class_distribution()
        for class_name, count in sorted(distribution.items(), key=lambda x: -x[1]):
            print(f"  {class_name}: {count}")

        print(f"{'='*80}\n")


def main():
    """Main entry point for batch generation."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic fridge image dataset")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--start-seed',
        type=int,
        help='Starting seed (overrides config)'
    )
    parser.add_argument(
        '--num-images',
        type=int,
        help='Number of images to generate (overrides config)'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Test setup without generating images'
    )

    args = parser.parse_args()

    # Initialize generator
    generator = BatchGenerator(args.config)

    if args.test:
        # Test mode
        print("Running setup test...")
        if generator.test_setup():
            print("\n✓ All tests passed!")

            # Generate one test image
            print("\nGenerating test image...")
            image_id = generator.generate_single_image(seed=0)
            if image_id:
                print(f"✓ Test image generated successfully: {image_id}")
            else:
                print("✗ Test image generation failed")
    else:
        # Full generation
        generator.generate_batch(
            start_seed=args.start_seed,
            num_images=args.num_images
        )


if __name__ == "__main__":
    main()
