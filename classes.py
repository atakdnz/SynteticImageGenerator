FRIDGE_CLASSES = [
    # Dairy (4) - Common in Turkish breakfast/meals
    "milk",
    "eggs",
    "cheese",
    "yogurt",

    # Fruits (4)
    "apple",
    "orange",
    "lemon",
    "strawberries",

    # Vegetables (5) - Cucumber & tomato very common in Turkish cuisine
    "tomato",
    "carrot",
    "lettuce",
    "cucumber",
    "broccoli",

    # Proteins (1)
    "chicken",

    # Beverages (2)
    "juice",
    "water_bottle",

    # Condiments (1)
    "ketchup",
]

# Total: 17 classes
# Target: 1,200-1,500 images with 8-15 items per image
# Expected instances per class: 700-1,000

# Turkish context frequency weights (for generation)
TURKISH_FREQUENCY_WEIGHTS = {
    # Very common in Turkish fridges (higher probability)
    "cucumber": 0.8,
    "tomato": 1.5,
    "yogurt": 1.4,
    "cheese": 1.0,
    "eggs": 2.0,

    # Common (normal probability)
    "milk": 2.0,
    "lettuce": 1.0,
    "carrot": 0.8,
    "apple": 1.8,
    "orange": 1.5,
    "lemon": 0.8,
    "broccoli": 0.5,
    "water_bottle": 1.2,

    # Less common (lower probability)
    "strawberries": 0.5,
    "chicken": 1.3,
    "juice": 0.6,
    "ketchup": 0.7,
}