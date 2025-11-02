import pandas as pd
import os

# Path to your training CSV
CSV_PATH = "data/train.csv"
OUTPUT_PATH = "data/train_with_path.csv"

# Folder where your images are stored
IMAGE_DIR = "data/images"

# Read CSV
df = pd.read_csv(CSV_PATH)
df["image_path"] = df["sample_id"].apply(lambda x: os.path.join(IMAGE_DIR, f"{x}.jpg")
                                         
                                              )
df["image_path"] = df["image_path"].apply(lambda x: str(x).replace("\\", "/"))
df.to_csv(OUTPUT_PATH, index=False)

print(f"✅ Added image_path column and saved to {OUTPUT_PATH}")