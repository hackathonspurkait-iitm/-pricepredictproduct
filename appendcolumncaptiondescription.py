import pandas as pd

# === CONFIG ===
captions_file = "data/train_with_captions.csv"
features_file = "data/train_with_features.csv"
output_file = "train_features_with_captions.csv"

# Column names (edit these if yours differ)
caption_col = "image_caption"
description_col = "product_description"



# === LOAD ===
captions_df = pd.read_csv(captions_file)
features_df = pd.read_csv(features_file)

# === REPLACE NaN WITH SPACE ===
captions_df[caption_col] = captions_df[caption_col].fillna(' ')
features_df[description_col] = features_df[description_col].fillna(' ')

# === APPEND CAPTION TO DESCRIPTION ===
features_df[description_col] = (
    features_df[description_col].astype(str).replace('nan', ' ') + " " +
    captions_df[caption_col].astype(str).replace('nan', ' ')
).str.replace('nan', ' ').str.strip()

# === SAVE ===
features_df.to_csv(output_file, index=False)
print(f"✅ Merged file saved as: {output_file}")
