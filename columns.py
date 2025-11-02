import pandas as pd

df=pd.read_csv("data/train_with_features.csv")

print(df["unit"].unique())