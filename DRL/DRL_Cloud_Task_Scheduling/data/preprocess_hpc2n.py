import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("data/hpc2n_raw.csv")

df = df.dropna()
df = df[df["run_time"] > 0]

scaler = MinMaxScaler()
df["norm_run_time"] = scaler.fit_transform(df[["run_time"]])

df = df.sort_values(by="submit_time")

df.to_csv("data/processed_tasks.csv", index=False)

print("✅ HPC2N preprocessing completed")
print(df.head())
