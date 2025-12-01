#!/usr/bin/env python3
"""
Main script for generating synthetic fridge dataset.

This is a convenience script that wraps the batch generator.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.generation.batch_generator import main

if __name__ == "__main__":
    main()
