import os
import re
import queue
import threading
import pandas as pd
from tqdm import tqdm
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
from itertools import islice

# =============================
# Configuration
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CSV_PATH = os.path.join(DATA_DIR, "train_with_path.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "train_with_captions.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CAPTION_MODEL = "Salesforce/blip2-flan-t5-xl"
BATCH_SIZE = 15 # increase if GPU memory allows
SAVE_INTERVAL = 50
PREFETCH_QUEUE_SIZE = 4  # number of batches to prefetch

torch.backends.cudnn.benchmark = True
torch.manual_seed(42)

# =============================
# Load model
# =============================
print("🔹 Loading BLIP-2 model...")
processor = Blip2Processor.from_pretrained(CAPTION_MODEL)
model = Blip2ForConditionalGeneration.from_pretrained(
    CAPTION_MODEL,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
).to(DEVICE)
model = torch.compile(model)  # PyTorch 2.0+ optimization
model.eval()

# =============================
# Load CSV
# =============================
df = pd.read_csv(CSV_PATH)
if "image_path" not in df.columns:
    raise ValueError("❌ CSV must have an 'image_path' column.")
if "image_caption" not in df.columns:
    df["image_caption"] = ""

# =============================
# Helper functions
# =============================
def clean_caption(caption: str) -> str:
    caption = caption.strip()
    caption = re.sub(r"\s+", " ", caption)
    return caption.capitalize()

def batch_iter(iterable, batch_size):
    it = iter(iterable)
    while True:
        batch = list(islice(it, batch_size))
        if not batch:
            break
        yield batch

# =============================
# Prefetching Thread
# =============================
def prefetch_batches(df, queue_obj, batch_size):
    for batch in batch_iter(df.iterrows(), batch_size):
        images, indices = [], []
        for i, row in batch:
            path = str(row["image_path"])
            if not os.path.exists(path):
                continue
            try:
                with Image.open(path).convert("RGB") as img:
                    images.append(img.copy())
                    indices.append(i)
            except Exception as e:
                tqdm.write(f"⚠️ Skipped {path}: {e}")
                df.loc[i, "image_caption"] = ""
        queue_obj.put((indices, images))
    queue_obj.put(None)  # signal end

# =============================
# Run caption generation
# =============================
print("⚡ Generating captions (async batched mode)...")

q = queue.Queue(maxsize=PREFETCH_QUEUE_SIZE)
prefetch_thread = threading.Thread(target=prefetch_batches, args=(df, q, BATCH_SIZE))
prefetch_thread.start()

batch_idx = 0
while True:
    item = q.get()
    if item is None:
        break
    indices, images = item
    if not images:
        continue

    inputs = processor(images=images, return_tensors="pt", padding=True).to(
        DEVICE, torch.float16 if DEVICE == "cuda" else torch.float32
    )

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
        generated_ids = model.generate(**inputs, max_new_tokens=40)
        captions = processor.batch_decode(generated_ids, skip_special_tokens=True)

    for i, caption in zip(indices, captions):
        df.loc[i, "image_caption"] = clean_caption(caption)

    batch_idx += 1
    if batch_idx % SAVE_INTERVAL == 0:
        df.to_csv(OUTPUT_CSV, index=False)
        tqdm.write(f"💾 Progress saved ({batch_idx * BATCH_SIZE} images processed)")

# Final save
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Captions saved to: {OUTPUT_CSV}")
