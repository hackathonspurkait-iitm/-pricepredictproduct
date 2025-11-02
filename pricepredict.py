import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tqdm import tqdm
import numpy as np
import os

# -----------------------
# Config
# -----------------------
CSV_PATH = "C:/Users/user/Desktop/IITM/Hackathon/data/train_with_path.csv"   # must have: description, image, price columns
MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 8
EPOCHS = 5
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)
# -----------------------
# Dataset
# -----------------------
class ProductDataset(Dataset):
    def __init__(self, df, processor):
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        text = str(row["catalog_content"])

        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "price": torch.tensor(float(row["price"]), dtype=torch.float)
        }

# -----------------------
# Model (CLIP + Regression Head)
# -----------------------
class CLIPPriceRegressor(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.clip = base_model
        self.regressor = nn.Sequential(
            nn.Linear(base_model.config.projection_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1)
        )

        # Optionally freeze CLIP
        for param in self.clip.parameters():
            param.requires_grad = False

    def forward(self, pixel_values, input_ids, attention_mask):
        image_features = self.clip.get_image_features(pixel_values=pixel_values)
        text_features = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)

        # Normalize
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        # Combine image + text features
        combined = torch.cat([image_features, text_features], dim=1)

        # Predict price
        out = self.regressor(combined)
        return out.squeeze(1)

# -----------------------
# Load data
# -----------------------
df = pd.read_csv(CSV_PATH)
train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)

processor = CLIPProcessor.from_pretrained(MODEL_NAME)
clip_model = CLIPModel.from_pretrained(MODEL_NAME)

train_dataset = ProductDataset(train_df, processor)
val_dataset = ProductDataset(val_df, processor)
def collate_fn(batch):
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    texts = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    prices = torch.stack([item["price"] for item in batch])

    # Pad text sequences to the same length
    input_ids = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=0)
    attention_mask = torch.nn.utils.rnn.pad_sequence(attention_masks, batch_first=True, padding_value=0)

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "price": prices
    }

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

# -----------------------
# Initialize model
# -----------------------
model = CLIPPriceRegressor(clip_model).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

# -----------------------
# Training loop
# -----------------------
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        pixel_values = batch["pixel_values"].to(DEVICE)
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        prices = batch["price"].to(DEVICE)

        optimizer.zero_grad()
        preds = model(pixel_values, input_ids, attention_mask)
        loss = loss_fn(preds, prices)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    print(f"Train Loss: {avg_train_loss:.4f}")

    # -----------------------
    # Validation
    # -----------------------
    model.eval()
    preds_list, labels_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(DEVICE)
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            prices = batch["price"].to(DEVICE)

            preds = model(pixel_values, input_ids, attention_mask)
            preds_list.extend(preds.cpu().numpy())
            labels_list.extend(prices.cpu().numpy())

    mae = mean_absolute_error(labels_list, preds_list)
    rmse = np.sqrt(mean_squared_error(labels_list, preds_list))
    print(f"Validation MAE: {mae:.2f}, RMSE: {rmse:.2f}")

# -----------------------
# Save model
# -----------------------
torch.save(model.state_dict(), "clip_price_regressor.pt")
print("✅ Model trained and saved successfully.")
