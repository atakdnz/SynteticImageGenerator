# promptGenerator.py - Updated for 17-class Turkish fridge dataset

import random
from classes import FRIDGE_CLASSES, TURKISH_FREQUENCY_WEIGHTS

# Map class names to descriptive prompt text
CLASS_TO_PROMPT = {
    # Dairy
    "milk": "milk carton",
    "eggs": "eggs carton",
    "cheese": "cheese block",
    "yogurt": "yogurt cup",

    # Fruits
    "apple": "red apple",
    "orange": "orange",
    "lemon": "lemon",
    "strawberries": "strawberries container",

    # Vegetables
    "tomato": "tomatoes",
    "carrot": "carrots",
    "lettuce": "lettuce head",
    "cucumber": "cucumber",
    "broccoli": "broccoli",

    # Proteins
    "chicken": "chicken wrapped",

    # Beverages
    "juice": "juice bottle",
    "water_bottle": "water bottle",

    # Condiments
    "ketchup": "ketchup bottle",
}

ZONES = ["top shelf", "middle shelf", "bottom shelf", "door shelf", "crisper drawer"]

FRIDGE_STYLES = [
    "modern stainless steel refrigerator",
    "white classic refrigerator",
    "retro style fridge",
    "french door refrigerator",
    "mini fridge",
    "black matte finish refrigerator",
    "side-by-side refrigerator",
    "compact apartment refrigerator",
    "premium smart refrigerator",
    "vintage refrigerator",
]

LIGHTING = [
    "soft LED lighting, moderately lit interior, balanced exposure",
    "warm yellow refrigerator light, cozy atmosphere, warm tones",
    "dim low light, darker interior, low exposure, shadowy",
    "natural sunlight streaming in from open door, moderate daylight",
    "cool white LED strip lights, moderate lighting, cold tones",
    "soft ambient evening light, gentle illumination, warm glow, slightly dark",
    "normal indoor lighting, natural exposure, balanced brightness",
    "blue-tinted LED light, cool temperature, modern lighting, slightly dim",
]

# Camera angles and conditions for variety
CAMERA_ANGLES = [
    "straight-on view",
    "slightly angled view",
    "centered perspective",
    "front facing view",
]

FRIDGE_CONDITIONS = [
    "clean and organized",
    "well-maintained",
    "spotless interior",
    "neat arrangement",
    "freshly cleaned",
]

FULLNESS = [
    ("nearly empty", 3, 5),
    ("moderately stocked", 8, 12),
    ("well stocked", 12, 16),
    ("fully packed", 16, 20),
]

def generate_prompt(seed=None, use_turkish_weights=True, target_items=None):
    """
    Generate a prompt for fridge image generation.

    Args:
        seed: Random seed for reproducibility
        use_turkish_weights: If True, use Turkish frequency weights
        target_items: Specific number of items (overrides fullness-based selection)

    Returns:
        dict with 'positive', 'negative' prompts and metadata
    """
    if seed is not None:
        random.seed(seed)

    # Pick random settings
    style = random.choice(FRIDGE_STYLES)
    light = random.choice(LIGHTING)
    fullness_name, min_items, max_items = random.choice(FULLNESS)
    angle = random.choice(CAMERA_ANGLES)
    condition = random.choice(FRIDGE_CONDITIONS)

    # Determine number of items
    if target_items:
        num_items = target_items
    else:
        num_items = random.randint(min_items, max_items)

    # Select items with Turkish frequency weighting
    if use_turkish_weights:
        # Create weighted list
        weighted_classes = []
        for cls in FRIDGE_CLASSES:
            weight = TURKISH_FREQUENCY_WEIGHTS.get(cls, 1.0)
            # Add class multiple times based on weight
            count = int(weight * 10)  # Scale to reasonable integer
            weighted_classes.extend([cls] * count)

        # Sample from weighted list (with replacement, then deduplicate)
        selected_classes = []
        attempts = 0
        max_attempts = num_items * 3
        while len(selected_classes) < min(num_items, len(FRIDGE_CLASSES)) and attempts < max_attempts:
            cls = random.choice(weighted_classes)
            if cls not in selected_classes:
                selected_classes.append(cls)
            attempts += 1
    else:
        # Simple random sampling without weights
        selected_classes = random.sample(
            FRIDGE_CLASSES,
            min(num_items, len(FRIDGE_CLASSES))
        )

    # Convert class names to prompt descriptions
    selected_items_prompts = [CLASS_TO_PROMPT[cls] for cls in selected_classes]

    # Create item descriptions with locations
    item_descriptions = []
    for item in selected_items_prompts:
        zone = random.choice(ZONES)
        item_descriptions.append(f"{item} on {zone}")

    items_text = ", ".join(item_descriptions)

    # More realistic prompt with better placement and natural look
    # Put lighting at the beginning for emphasis
    # Everything sharp for object detection - no bokeh/blur
    prompt = f"""{light}, interior view of a {style}, {fullness_name}, {condition}, {angle}, containing: {items_text}, natural placement, items properly arranged in refrigerator shelves, all items fit within shelf boundaries, proper proportions, items not extending through shelves, realistic shadows, proper scale, professional food photography, everything in focus, sharp focus throughout, all items clearly visible, no depth of field, no bokeh, high detail, photorealistic, 8k quality"""

    negative = "blurry, low quality, distorted, unrealistic colors, cartoon, anime, drawing, painting, text, watermark, logo, floating items, copy-paste, photoshop artifacts, fake looking, artificial placement, items hovering, unrealistic lighting, bad composition, cluttered, overexposed, too bright, washed out, blown out highlights, items extending through shelves, objects clipping through surfaces, incorrect proportions, oversized items, bokeh, depth of field, background blur, out of focus, selective focus, blurred items"

    return {
        "positive": prompt,
        "negative": negative,
        "metadata": {
            "style": style,
            "fullness": fullness_name,
            "lighting": light,
            "items": selected_classes,  # Store class names for labeling
            "item_prompts": selected_items_prompts,  # Store prompt text
            "num_items": len(selected_classes),
            "seed": seed,
            "turkish_weights": use_turkish_weights
        }
    }

# Generate 5 test prompts
if __name__ == "__main__":
    print("="*80)
    print("GENERATED TEST PROMPTS")
    print("="*80)
    
    for i in range(5):
        result = generate_prompt(seed=i)
        print(f"\n--- Prompt {i+1} (seed={i}) ---")
        print(f"Style: {result['metadata']['style']}")
        print(f"Fullness: {result['metadata']['fullness']}")
        print(f"Items: {len(result['metadata']['items'])}")
        print(f"\nPOSITIVE:\n{result['positive']}")
        print(f"\nNEGATIVE:\n{result['negative']}")
        print("="*80)