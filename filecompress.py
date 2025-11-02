import pandas as pd

df=pd.read_csv("data/categorystandardised.csv")
# Remove the column (if it exists)

df = df.drop(columns=["unit"])
df.to_csv("data.csv", index=False)



