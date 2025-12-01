# Quick Start Guide

This guide will get you generating synthetic fridge images in 10 minutes.

## Prerequisites Checklist

- [ ] ComfyUI installed and running
- [ ] Python 3.9+ installed
- [ ] ComfyUI workflow for fridge images ready

## Step-by-Step Setup

### 1. Export Your ComfyUI Workflow (5 minutes)

1. Open ComfyUI: http://127.0.0.1:8188
2. Load your fridge generation workflow
3. Go to Settings → Enable "Dev mode Options"
4. Click "Save (API Format)"
5. Save as: `config/workflow_api.json`

**Important:** The code assumes your workflow has nodes with these characteristics:
- Positive prompt node: CLIPTextEncode (typically node 6)
- Negative prompt node: CLIPTextEncode (typically node 7)
- You may need to adjust node IDs in `src/generation/comfyui_client.py` line 156-161

### 2. Install Core Dependencies (2 minutes)

```bash
cd /Users/atakan/Desktop/Projeler/SynteticImageGenerator

# Install basic dependencies (no internet needed if cached)
pip install Pillow numpy pyyaml websocket-client requests opencv-python imagehash pandas matplotlib seaborn tqdm
```

### 3. Test Everything (2 minutes)

```bash
# Test ComfyUI connection
python src/generation/comfyui_client.py
```

Expected output:
```
ComfyUI connected. System stats: {...}
✓ ComfyUI connection successful
```

If failed:
- Make sure ComfyUI is running: `python main.py --listen` (in ComfyUI directory)
- Check if port 8188 is correct

### 4. Generate Your First Image (1 minute)

```bash
python scripts/generate_dataset.py --test
```

This will:
1. Test all systems
2. Generate 1 test image
3. Save to `data/generated_images/fridge_000000.png`

Check the image! If it looks good, you're ready for batch generation.

### 5. Generate Small Batch (Optional - 30 minutes)

Before committing to 1,350 images, generate a small batch:

```bash
# Generate 50 test images
python scripts/generate_dataset.py --num-images 50

# Check class distribution
python -c "from src.utils.metadata_manager import MetadataManager; m = MetadataManager('data/metadata'); print(m.get_class_distribution())"
```

Expected output: Balanced distribution across 17 classes

## Full Dataset Generation

Once you're happy with test images:

```bash
# Generate full dataset (1,350 images, ~4-5 hours on M1 Max)
python scripts/generate_dataset.py

# Monitor progress in terminal
# Images saved to: data/generated_images/
# Metadata saved to: data/metadata/
```

**Pro tips:**
- Run overnight or during off-hours
- Don't close ComfyUI while generating
- You can resume if interrupted: `python scripts/generate_dataset.py --start-seed N` (where N is last generated seed)

## What's Next?

After generation completes:

### Option A: Auto-Label (Requires Internet)

```bash
# Install Grounding DINO dependencies
pip install torch torchvision groundingdino-py transformers supervision

# Download model weights (~1.5GB)
mkdir -p weights
cd weights
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
cd ..

# Run auto-labeling (~1.5 hours for 1,350 images)
python scripts/auto_label.py
```

### Option B: Manual Labeling

Use Label Studio or CVAT:
```bash
pip install label-studio
label-studio
# Import images from data/generated_images/
```

### Final Steps

```bash
# Visualize results
python scripts/visualize_dataset.py

# Export to YOLO format
python scripts/export_yolo.py

# Train YOLOv8
pip install ultralytics
yolo detect train data=data/annotations/yolo/data.yaml model=yolov8n.pt epochs=100
```

## Common Issues

### "No module named 'classes'"

```bash
# Make sure you're in project root
cd /Users/atakan/Desktop/Projeler/SynteticImageGenerator
python scripts/generate_dataset.py
```

### "Failed to queue prompt"

- Check if ComfyUI is running
- Verify `config/workflow_api.json` exists
- Try generating one image manually in ComfyUI first

### "Out of memory"

Edit `config/config.yaml`:
```yaml
labeling:
  batch_size: 1  # Reduce from 4 to 1
```

### Images are blurry/low quality

- Check your ComfyUI workflow settings
- Increase steps, use better sampler
- Adjust CFG scale

## Getting Help

1. Check `README.md` for detailed documentation
2. Review configuration in `config/config.yaml`
3. Check logs in terminal for error messages

## Summary of Files You Need

- `config/workflow_api.json` - **YOU MUST CREATE THIS** (export from ComfyUI)
- `config/config.yaml` - Already created, you can edit
- `classes.py` - Already created with 17 classes
- All scripts in `scripts/` - Ready to use

Ready to generate? Run:
```bash
python scripts/generate_dataset.py --test
```

Good luck! 🚀
