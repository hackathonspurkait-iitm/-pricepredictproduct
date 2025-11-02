import os
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

# =============================
# Configuration
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "categorystandardised.csv")
EMBED_SAVE_PATH = os.path.join(DATA_DIR, "clip_embeddings.pt")
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =============================
# Load CLIP Model
# =============================
clip_model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)
clip_model.eval()

# =============================
# Read Data
# =============================
df = pd.read_csv(CSV_PATH)

# One-hot encode category
if "category" in df.columns:
    df = pd.get_dummies(df, columns=["category"], prefix="cat")

# Normalize numeric column
if "value_standardized" in df.columns:
    mean = df["value_standardized"].mean()
    std = df["value_standardized"].std() + 1e-6
    df["value_standardized"] = (df["value_standardized"] - mean) / std
else:
    df["value_standardized"] = 0.0

category_cols = [c for c in df.columns if c.startswith("cat_")]

# =============================
# Generate Embeddings
# =============================
all_image_embeds, all_name_embeds, all_desc_embeds, all_struct_feats, all_prices = [], [], [], [], []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating CLIP embeddings"):
    image_path = str(row["image_path"])
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        image = Image.new("RGB", (224, 224), color=(255, 255, 255))

    name = str(row.get("product_name", ""))
    desc = str(row.get("product_description", ""))
    bullets = str(row.get("bullet_points", ""))

    with torch.no_grad():
        img_inputs = processor(images=image, return_tensors="pt").to(DEVICE)
        name_inputs = processor(text=name, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        desc_inputs = processor(text=f"{bullets}. {desc}", return_tensors="pt", padding=True, truncation=True).to(DEVICE)

        img_emb = clip_model.get_image_features(**img_inputs)
        name_emb = clip_model.get_text_features(**name_inputs)
        desc_emb = clip_model.get_text_features(**desc_inputs)

    struct_feats = torch.tensor(
        [row["value_standardized"]] + list(row[category_cols].values),
        dtype=torch.float,
    ).unsqueeze(0)

    all_image_embeds.append(img_emb.cpu())
    all_name_embeds.append(name_emb.cpu())
    all_desc_embeds.append(desc_emb.cpu())
    all_struct_feats.append(struct_feats)
    all_prices.append(torch.tensor([row["price"]], dtype=torch.float))

# =============================
# Save Embeddings
# =============================
torch.save({
    "image_embeds": torch.cat(all_image_embeds),
    "name_embeds": torch.cat(all_name_embeds),
    "desc_embeds": torch.cat(all_desc_embeds),
    "structured_features": torch.cat(all_struct_feats),
    "prices": torch.cat(all_prices),
    "struct_dim": len(category_cols) + 1,
}, EMBED_SAVE_PATH)

print(f"✅ Saved all embeddings to {EMBED_SAVE_PATH}")
