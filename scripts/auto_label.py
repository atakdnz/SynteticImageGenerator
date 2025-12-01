#!/usr/bin/env python3
"""
Main script for auto-labeling generated images with Grounding DINO.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.labeling.grounding_dino_labeler import main

if __name__ == "__main__":
    main()
