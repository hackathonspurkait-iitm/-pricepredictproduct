import torch, time
from torch.utils.data import DataLoader
from transformers import AutoProcessor, AutoModel
from torchvision import transforms
from src.dataset import PriceDataset
from src.model import PriceRegressor, MAPELoss

from PIL import Image

MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"
CSV_PATH = "C:/Users/user/Desktop/IITM/Hackathon/data/train_with_path.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
EPOCHS = 6
LR = 1e-4

def collate(batch, processor):
    images = [b["image"] for b in batch]
    # Add the special image placeholder required by Qwen2-VL
    texts = [f"<|image|>\n{b['text']}" for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    enc = processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True)
    return enc, labels


def main():
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    backbone = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    embed_dim = backbone.config.hidden_size
    model = PriceRegressor(backbone, embed_dim).to(DEVICE)

    for p in model.backbone.parameters():
        p.requires_grad = False

    ds = PriceDataset(CSV_PATH, processor, transform=transforms.Resize((384,384)))
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate(b, processor))

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = MAPELoss()

    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for i, (inputs, labels) in enumerate(dl):
            inputs = {k:v.to(DEVICE) for k,v in inputs.items()}
            labels = labels.to(DEVICE)
            preds = model(**inputs)
            loss = loss_fn(preds, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            if i % 50 == 0:
                print(f"Epoch {epoch} step {i}: loss={loss.item():.4f}")
        print(f"Epoch {epoch} done — avg MAPE {total/len(dl):.4f}")

    torch.save(model.state_dict(), "models/trained_price_model.pt")
    print("✅ Model saved to models/trained_price_model.pt")

if __name__ == "__main__":
    main()
