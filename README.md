# Synthetic Fridge Food Detection Dataset Generator

Automated pipeline for generating synthetic fridge images and creating labeled datasets for object detection and counting tasks. Optimized for Turkish household fridges with 17 food classes.

## Features

- **Automated Image Generation**: Uses ComfyUI with WebSocket API for batch image generation
- **Smart Prompt Generation**: Turkish-frequency-weighted item selection for realistic fridge compositions
- **Semi-Automated Labeling**: Grounding DINO zero-shot detection for auto-labeling
- **Quality Assurance**: Built-in validation and consistency checks
- **YOLO Format Export**: Ready-to-train dataset in YOLOv8 format
- **M1 Optimization**: Full MPS (Metal Performance Shaders) support for M1/M2 Macs

## Dataset Specifications

- **Classes**: 17 food items optimized for Turkish fridges
  - Dairy: milk, eggs, cheese, yogurt
  - Fruits: apple, orange, lemon, strawberries
  - Vegetables: tomato, carrot, lettuce, cucumber, broccoli
  - Proteins: chicken
  - Beverages: juice, water_bottle
  - Condiments: ketchup

- **Target Size**: 1,200-1,500 images
- **Items per Image**: 3-20 items
- **Expected Instances**: 12,000-18,000 total object instances (~700-1,000 per class)
- **Annotation Format**: Bounding boxes (YOLO format)

## Project Structure

```
SynteticImageGenerator/
├── classes.py                      # Class definitions and Turkish frequency weights
├── promptGenerator.py              # Prompt generation with weighted sampling
├── config/
│   ├── config.yaml                # Main configuration file
│   └── workflow_api.json          # ComfyUI workflow (user-provided)
├── src/
│   ├── generation/
│   │   ├── comfyui_client.py      # WebSocket API client
│   │   └── batch_generator.py     # Batch generation orchestrator
│   ├── labeling/
│   │   └── grounding_dino_labeler.py  # Auto-labeling system
│   └── utils/
│       ├── metadata_manager.py    # Metadata handling
│       ├── yolo_converter.py      # YOLO format converter
│       └── visualization.py       # Visualization tools
├── scripts/
│   ├── generate_dataset.py        # Main generation script
│   ├── auto_label.py              # Auto-labeling script
│   ├── export_yolo.py             # YOLO export script
│   └── visualize_dataset.py       # Visualization script
├── data/                          # Generated data (created automatically)
└── requirements.txt               # Python dependencies
```

## Installation

### Prerequisites

1. **ComfyUI**: Install and run ComfyUI locally
   ```bash
   # Clone ComfyUI
   git clone https://github.com/comfyanonymous/ComfyUI.git
   cd ComfyUI

   # Install dependencies and run
   pip install -r requirements.txt
   python main.py --listen
   ```

2. **Python Environment**: Python 3.9+

### Install Dependencies

```bash
# Install core dependencies (works offline)
pip install Pillow numpy pyyaml websocket-client requests opencv-python imagehash pandas matplotlib seaborn tqdm pytest black
```

### Install Grounding DINO (When Internet Available)

```bash
# Install PyTorch with MPS support (M1 Max)
pip install torch torchvision

# Install Grounding DINO
pip install groundingdino-py transformers supervision

# Download Grounding DINO model weights
mkdir -p weights
cd weights
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
cd ..
```

## Quick Start

### Step 1: Export ComfyUI Workflow

1. Open ComfyUI in your browser (usually http://127.0.0.1:8188)
2. Create or load your fridge generation workflow
3. Enable "Dev mode Options" in Settings
4. Click "Save (API Format)" and save as `config/workflow_api.json`

### Step 2: Test Connection

```bash
python src/generation/comfyui_client.py
```

Should output: `✓ ComfyUI connection successful`

### Step 3: Generate Test Images

```bash
python scripts/generate_dataset.py --test
```

This will:
- Test all connections
- Generate 1 test image
- Save to `data/generated_images/`

### Step 4: Generate Full Dataset

```bash
# Generate 1,350 images (takes ~4-5 hours on M1 Max)
python scripts/generate_dataset.py

# Or specify custom parameters
python scripts/generate_dataset.py --num-images 1000 --start-seed 0
```

### Step 5: Auto-Label Images

```bash
# Label all generated images
python scripts/auto_label.py

# Results saved to data/annotations/auto/
```

### Step 6: Visualize Results

```bash
# Create visualization report
python scripts/visualize_dataset.py

# View class distribution, confidence scores, and sample images
# Output: data/quality_reports/visualizations/
```

### Step 7: Export to YOLO Format

```bash
# Convert to YOLO format with train/val/test splits
python scripts/export_yolo.py

# Dataset ready at: data/annotations/yolo/
```

## Configuration

Edit `config/config.yaml` to customize:

```yaml
dataset:
  total_images: 1350          # Number of images to generate
  train_split: 0.70           # 70% train
  val_split: 0.15             # 15% validation
  test_split: 0.15            # 15% test

comfyui:
  host: "127.0.0.1"
  port: 8188
  timeout: 300                # Seconds per image

labeling:
  confidence_threshold: 0.30  # Detection confidence threshold
  batch_size: 4               # Batch size for M1 Max (32GB)
```

## Advanced Usage

### Custom Class Weights

Edit `classes.py` to adjust Turkish frequency weights:

```python
TURKISH_FREQUENCY_WEIGHTS = {
    "cucumber": 1.5,   # Very common - appears more often
    "tomato": 1.5,
    "yogurt": 1.4,
    "cheese": 1.3,
    # ... etc
}
```

### Generate Specific Ranges

```bash
# Generate images 1000-2000
python scripts/generate_dataset.py --start-seed 1000 --num-images 1000
```

### Visualize Specific Images

```python
from src.utils.visualization import visualize_annotation

visualize_annotation(
    'data/generated_images/fridge_000042.png',
    'data/annotations/auto/fridge_000042.json'
)
```

### Check Class Distribution

```python
from src.utils.metadata_manager import MetadataManager

manager = MetadataManager('data/metadata')
distribution = manager.get_class_distribution()
print(distribution)
```

## Training YOLOv8

After exporting to YOLO format:

```bash
# Install ultralytics
pip install ultralytics

# Train YOLOv8
yolo detect train data=data/annotations/yolo/data.yaml model=yolov8n.pt epochs=100 imgsz=640
```

## Quality Assurance

The system includes automatic quality checks:

1. **Confidence Scoring**: Flags detections <0.5 confidence
2. **Metadata Consistency**: Ensures detected items match prompted items
3. **Class Distribution**: Monitors balance across all classes
4. **Duplicate Detection**: Identifies near-duplicate images

Quality reports saved to: `data/quality_reports/`

## Troubleshooting

### ComfyUI Connection Failed

- Ensure ComfyUI is running: `python main.py --listen`
- Check port (default: 8188)
- Try: `http://127.0.0.1:8188` in browser

### Grounding DINO Import Error

- Install dependencies: `pip install torch groundingdino-py`
- Download model weights (see Installation section)

### Low Detection Accuracy

- Lower `confidence_threshold` in `config.yaml`
- Check if ComfyUI generated clear, unblurred images
- Verify class names in prompts match expected items

### Out of Memory (M1 Mac)

- Reduce `batch_size` in `config.yaml` (try 2 or 1)
- Close other applications
- Consider generating in smaller batches

## Performance

**M1 Max (32GB) Benchmarks:**
- Image generation: ~12-15 seconds per image
- Auto-labeling: ~2-3 seconds per image
- Full dataset (1,350 images):
  - Generation: ~4-5 hours
  - Labeling: ~1.5 hours
  - Total: ~6 hours

## Next Steps

1. **Manual Validation**: Review auto-labeled images in Label Studio
2. **Model Training**: Train YOLOv8 on the dataset
3. **Real-World Testing**: Test trained model on real fridge images
4. **Iteration**: Regenerate specific classes if underrepresented

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{synthetic_fridge_dataset,
  title={Synthetic Fridge Food Detection Dataset Generator},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/SynteticImageGenerator}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- ComfyUI for image generation
- Grounding DINO for zero-shot object detection
- Ultralytics YOLOv8 for object detection framework
