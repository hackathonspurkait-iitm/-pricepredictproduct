import pandas as pd
import numpy as np

df=pd.read_csv("data/train_features_with_captions.csv")

unit_map = {
    # weight
    "g": "gram", "gram": "gram", "grams": "gram", "gramm": "gram",
    "gr": "gram", "grams(gm)": "gram",
    "kg": "kilogram", "pound": "pound", "pounds": "pound",
    "lb": "pound", "oz": "ounce", "ounce": "ounce", "ounces": "ounce",
    "7,2 oz": "ounce",

    # volume
    "fl oz": "fluid_ounce", "fl. oz": "fluid_ounce", "fl. oz.": "fluid_ounce",
    "fl ounce": "fluid_ounce", "fluid ounce": "fluid_ounce",
    "fluid ounces": "fluid_ounce", "fluid ounce(s)": "fluid_ounce",
    "fl.oz": "fluid_ounce", "mililitro": "milliliter",
    "millilitre": "milliliter", "milliliter": "milliliter", "ml": "milliliter",
    "ltr": "liter", "liters": "liter", "l": "liter",

    # count / packaging
    "count": "count", "each": "count", "ct": "count", "unità": "count",
    "units": "count", "piece": "count", "pack": "pack", "packs": "pack",
    "per box": "pack", "per package": "pack", "per carton": "pack",
    "box": "pack", "box/12": "pack", "bag": "pack", "bottle": "pack",
    "bottles": "pack", "can": "pack", "carton": "pack",
    "pouch": "pack", "bucket": "pack", "jar": "pack",
    "product_weight": "count", "paper cupcake liners": "count",
    "k-cups": "pack", "capsule": "pack", "ziplock bags": "pack",
    "tea bags": "pack", "24": "pack", "8": "pack", "1": "count",

    # area / length
    "in": "inch", "foot": "foot", "sq ft": "square_foot",

    # misc / unknown
    "none": "unknown", "-": "unknown", "---": "unknown", np.nan: "unknown"
}

df["unit_normalized"] = df["unit"].map(lambda x: unit_map.get(str(x).strip().lower(), "unknown"))


category_map = {
    "gram": "weight",
    "kilogram": "weight",
    "ounce": "weight",
    "pound": "weight",

    "milliliter": "volume",
    "liter": "volume",
    "fluid_ounce": "volume",

    "inch": "length",
    "foot": "length",
    "square_foot": "area",

    "count": "count",
    "pack": "count",

    "unknown": "unknown"
}

df["category"] = df["unit_normalized"].map(category_map)



conversion_to_standard = {
    # weight → kilograms
    "gram": 0.001,
    "kilogram": 1,
    "ounce": 0.0283495,
    "pound": 0.453592,

    # volume → liters
    "milliliter": 0.001,
    "liter": 1,
    "fluid_ounce": 0.0295735,

    # length → meters
    "inch": 0.0254,
    "foot": 0.3048,
    "square_foot": 0.092903,

    # count / pack leave as 1
    "count": 1,
    "pack": 1,
    "unknown": 1
}

df["value_standardized"] = df.apply(
    lambda r: r["value"] * conversion_to_standard.get(r["unit_normalized"], 1),
    axis=1
)

df.to_csv("categorystandardised.csv")