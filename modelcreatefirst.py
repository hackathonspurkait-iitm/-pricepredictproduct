from transformers import AutoModel, AutoProcessor

model_id = "Qwen/Qwen2-VL-7B-Instruct"
save_path = "models/base_model"

print("🔽 Downloading model and processor...")
model = AutoModel.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)

print("💾 Saving locally...")
model.save_pretrained(save_path)
processor.save_pretrained(save_path)

print(f"✅ Model and processor saved to {save_path}")
