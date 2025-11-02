

import os
import pandas as pd
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# -----------------------------
# CONFIGURATION
# -----------------------------
CSV_PATH = "train.csv"       # Input CSV
OUTPUT_DIR = "./images"         # Directory for downloaded images
MAX_WORKERS = 32                # Number of parallel threads
TIMEOUT = 10                    # Seconds before request timeout

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv(CSV_PATH)

# -----------------------------
# DOWNLOAD FUNCTION
# -----------------------------
def download_image(row):
    """Downloads a single image and saves it locally using idx as filename."""
    idx = str(row["sample_id"])
    url = row["image_link"]
    file_path = os.path.join(OUTPUT_DIR, f"{idx}.jpg")

    # Skip if already downloaded
    if os.path.exists(file_path):
        return file_path

    try:
        response = requests.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
        image.save(file_path)
    except Exception:
        # Fallback: save blank image on failure
        Image.new("RGB", (224, 224), (255, 255, 255)).save(file_path)

    return file_path


# -----------------------------
# PARALLEL DOWNLOAD LOOP
# -----------------------------
local_paths = [None] * len(df)

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {executor.submit(download_image, row): i for i, row in df.iterrows()}

    for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading images"):
        i = futures[future]
        try:
            local_paths[i] = future.result()
        except Exception:
            local_paths[i] = os.path.join(OUTPUT_DIR, f"{df.iloc[i]['idx']}.jpg")


print(f"✅ All images downloaded in parallel and saved under {OUTPUT_DIR}")
