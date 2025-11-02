import os
import re
import pandas as pd

# --- Unit conversion dictionary ---
UNIT_CONVERSIONS = {
    "gram": 1.0,
    "g": 1.0,
    "kg": 1000.0,
    "milligram": 0.001,
    "mg": 0.001,
    "ounce": 28.35,
    "oz": 28.35,
    "pound": 453.6,
    "lb": 453.6,
    "liter": 1000.0,
    "l": 1000.0,
    "ml": 1.0,
    "meter": 100.0,
    "m": 100.0,
    "cm": 1.0,
    "inch": 2.54,
    "dozen": 12.0
}


def parse_metadata(text: str):
    """Extract structured fields like item name, bullets, description, value, and unit."""
    if not isinstance(text, str):
        return {}, None

    text = text.replace("\r", "\n").strip()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    
    data = {
        "item_name": "",
        "bullet_points": [],
        "product_description": "",
        "value": None,
        "unit": None,
        "numeric_value": None,
    }

    bullet_re = re.compile(r"Bullet\s*Point\s*\d*[:\-]?\s*(.*)", re.IGNORECASE)

    for line in lines:
        if line.lower().startswith("item name"):
            data["item_name"] = line.split(":", 1)[-1].strip()
        elif bullet_re.match(line):
            data["bullet_points"].append(bullet_re.match(line).group(1).strip())
        elif line.lower().startswith("value"):
            try:
                data["value"] = float(re.findall(r"[\d.]+", line)[0])
            except IndexError:
                pass
        elif line.lower().startswith("unit"):
            data["unit"] = line.split(":", 1)[-1].strip().lower()
        elif line.lower().startswith("product description"):
            data["product_description"] = line.split(":", 1)[-1].strip()
        else:
            # Append any remaining text to description
            data["product_description"] += " " + line

    # compute numeric_value in a common base (e.g., grams or base unit)
    unit_factor = UNIT_CONVERSIONS.get(data["unit"], 1.0)
    if data["value"] is not None:
        data["numeric_value"] = data["value"] * unit_factor

    # Clean whitespace
    data["product_description"] = data["product_description"].strip()
    return data


def process_csv(csv_path: str, output_path: str):
    df = pd.read_csv(csv_path)

    all_data = []
    for _, row in df.iterrows():
        parsed = parse_metadata(row["catalog_content"])
        all_data.append(parsed)

    parsed_df = pd.DataFrame(all_data)
    result = pd.concat([df, parsed_df], axis=1)

    # Save the enriched CSV with structured metadata columns
    result.to_csv(output_path, index=False)
    print(f"✅ Processed file saved at: {output_path}")


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    INPUT_CSV = os.path.join(DATA_DIR, "train_with_path.csv")
    OUTPUT_CSV = os.path.join(DATA_DIR, "train_with_features.csv")

    process_csv(INPUT_CSV, OUTPUT_CSV)
