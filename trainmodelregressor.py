import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

# =============================
# Configuration
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "categorystandardised.csv")
IMAGE_DIR = os.path.join(DATA_DIR, "images")

MODEL_NAME = "openai/clip-vit-base-patch32"
EPOCHS = 5
BATCH_SIZE = 16
LR_HEAD = 1e-4
LR_CLIP = 5e-6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =============================
# Dataset
# =============================
class PriceDataset(Dataset):
    def __init__(self, csv_path, processor):
        self.df = pd.read_csv(csv_path)
        self.processor = processor
        # ===================================================
        # 🔹 Handle Missing Values
        # ===================================================

        # 1. Fill numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            self.df[col].fillna(self.df[col].median(), inplace=True)  # median is more robust than mean

        # 2. Fill text columns
        text_cols = ["product_name", "product_description", "bullet_points"]
        for col in text_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna(" ")

        # 3. Handle category column
        if "category" in self.df.columns:
            self.df["category"] = self.df["category"].fillna("unknown")

        else:
            raise ValueError("❌ CSV must contain an 'image_path' column.")

        # 5. Handle missing target (price)
        if "price" in self.df.columns:
            missing_prices = self.df["price"].isna().sum()
            if missing_prices > 0:
                print(f"⚠️ Found {missing_prices} missing prices — dropping those rows.")
                self.df = self.df.dropna(subset=["price"])
        else:
            raise ValueError("❌ CSV must contain a 'price' column.")

        # One-hot encode category
        if "category" in self.df.columns:
            self.df = pd.get_dummies(self.df, columns=["category"], prefix="cat")
        self.category_cols = [c for c in self.df.columns if c.startswith("cat_")]

        # Normalize quantity column
        if "value_standardized" in self.df.columns:
            mean = self.df["value_standardized"].mean()
            std = self.df["value_standardized"].std() + 1e-6
            self.df["value_standardized"] = (self.df["value_standardized"] - mean) / std
        else:
            self.df["value_standardized"] = 0.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = str(row["image_path"])
        price = torch.tensor(row["price"], dtype=torch.float)

        # Separate text inputs
        name = str(row.get("product_name", ""))
        desc = str(row.get("product_description", ""))
        bullets = str(row.get("bullet_points", ""))

        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"❌ Image not found: {image_path}")

        # Process text and image separately
        name_inputs = self.processor(text=name, return_tensors="pt", padding=True, truncation=True)
        desc_inputs = self.processor(text=f"{bullets}. {desc}", return_tensors="pt", padding=True, truncation=True)
        image_inputs = self.processor(images=image, return_tensors="pt")

        # Structured numeric + OHE
        struct_cols = ["value_standardized"] + self.category_cols
        structured_features = torch.tensor(
            row[struct_cols].values.astype(np.float32),
            dtype=torch.float,
        )

        return {
            "image_pixel_values": image_inputs["pixel_values"].squeeze(0),
            "name_input_ids": name_inputs["input_ids"].squeeze(0),
            "name_attention_mask": name_inputs["attention_mask"].squeeze(0),
            "desc_input_ids": desc_inputs["input_ids"].squeeze(0),
            "desc_attention_mask": desc_inputs["attention_mask"].squeeze(0),
            "price": price,
            "structured_features": structured_features,
        }

# =============================
# Collate Function
# =============================
def collate_fn(batch):
    def pad_and_stack(key):
        seqs = [b[key] for b in batch]
        max_len = max(x.size(0) for x in seqs)
        return torch.stack([
            torch.cat([x, torch.zeros(max_len - x.size(0), dtype=torch.long)]) for x in seqs
        ])

    pixel_values = torch.stack([b["image_pixel_values"] for b in batch])
    prices = torch.stack([b["price"] for b in batch])
    structured_features = torch.stack([b["structured_features"] for b in batch])

    name_input_ids = pad_and_stack("name_input_ids")
    name_attention_mask = pad_and_stack("name_attention_mask")
    desc_input_ids = pad_and_stack("desc_input_ids")
    desc_attention_mask = pad_and_stack("desc_attention_mask")

    return {
        "pixel_values": pixel_values,
        "name_input_ids": name_input_ids,
        "name_attention_mask": name_attention_mask,
        "desc_input_ids": desc_input_ids,
        "desc_attention_mask": desc_attention_mask,
        "price": prices,
        "structured_features": structured_features,
    }

# =============================
# Model Definition
# =============================
class MultiTextCrossAttentionRegressor(nn.Module):
    def __init__(self, embed_dim=512, hidden_dim=1024, num_heads=8, struct_dim=0, dropout=0.3):
        super().__init__()
        self.cross_name_img = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_desc_img = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.struct_proj = nn.Sequential(
            nn.Linear(struct_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        ) if struct_dim > 0 else None

        total_in = embed_dim * 3 + (embed_dim if struct_dim > 0 else 0)
        self.ffn = nn.Sequential(
            nn.Linear(total_in, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, image_embeds, name_embeds, desc_embeds, structured_features=None):
        image_embeds = F.normalize(image_embeds.unsqueeze(1), p=2, dim=-1)
        name_embeds = F.normalize(name_embeds.unsqueeze(1), p=2, dim=-1)
        desc_embeds = F.normalize(desc_embeds.unsqueeze(1), p=2, dim=-1)

        name_img_out, _ = self.cross_name_img(name_embeds, image_embeds, image_embeds)
        desc_img_out, _ = self.cross_desc_img(desc_embeds, image_embeds, image_embeds)

        fused = torch.cat([
            name_img_out.squeeze(1),
            desc_img_out.squeeze(1),
            image_embeds.squeeze(1)
        ], dim=1)

        if structured_features is not None and self.struct_proj is not None:
            struct_emb = self.struct_proj(structured_features)
            fused = torch.cat([fused, struct_emb], dim=1)

        return self.ffn(fused).squeeze(-1)

# =============================
# SMAPE Loss
# =============================
def smape_loss(y_pred, y_true, eps=1e-6):
    numerator = torch.abs(y_pred - y_true)
    denominator = (torch.abs(y_true) + torch.abs(y_pred)).clamp(min=eps) / 2.0
    return torch.mean(numerator / denominator) * 100.0

# =============================
# Data + Model Setup
# =============================
processor = CLIPProcessor.from_pretrained(MODEL_NAME)
clip_model = CLIPModel.from_pretrained(MODEL_NAME)

tmp_df = pd.read_csv(CSV_PATH)
tmp_df = pd.get_dummies(tmp_df, columns=["category"], prefix="cat")
struct_dim = 1 + len([c for c in tmp_df.columns if c.startswith("cat_")])  # quantity + OHE

dataset = PriceDataset(CSV_PATH, processor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

regressor = MultiTextCrossAttentionRegressor(embed_dim=512, struct_dim=struct_dim).to(DEVICE)
clip_model = clip_model.to(DEVICE)

optimizer = torch.optim.AdamW([
    {"params": regressor.parameters(), "lr": LR_HEAD},
    {"params": clip_model.parameters(), "lr": LR_CLIP},
])

# =============================
# Training Loop
# =============================
for epoch in range(EPOCHS):
    clip_model.train()
    regressor.train()
    running_loss = 0.0

    for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
        pixel_values = batch["pixel_values"].to(DEVICE)
        name_ids = batch["name_input_ids"].to(DEVICE)
        name_mask = batch["name_attention_mask"].to(DEVICE)
        desc_ids = batch["desc_input_ids"].to(DEVICE)
        desc_mask = batch["desc_attention_mask"].to(DEVICE)
        struct_feats = batch["structured_features"].to(DEVICE)
        prices = batch["price"].to(DEVICE)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda',enabled=True):
            img_out = clip_model.get_image_features(pixel_values)
            name_out = clip_model.get_text_features(input_ids=name_ids, attention_mask=name_mask)
            desc_out = clip_model.get_text_features(input_ids=desc_ids, attention_mask=desc_mask)
            pred = regressor(img_out, name_out, desc_out, struct_feats)
            loss = smape_loss(pred, prices)

        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(loader)
    print(f"✅ Epoch {epoch+1}/{EPOCHS} — SMAPE: {avg_loss:.4f}%")


# =============================
# Save Model
# =============================
save_path = os.path.join(BASE_DIR, "price_predict_model_quantity.pth")
torch.save({
    "clip_model": clip_model.state_dict(),
    "regressor": regressor.state_dict(),
}, save_path)

print(f"\n🎯 Training complete. Model saved at: {save_path}")
