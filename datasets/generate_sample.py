
import numpy as np
import pandas as pd
from pathlib import Path

from cleaning.corruption import DataCorruptor

rng = np.random.default_rng(42)

df = pd.DataFrame({
    "age": rng.integers(18, 65, 1000),
    "salary": rng.integers(30000, 150000, 1000),
    "spending_score": rng.integers(1, 101, 1000),
    "years_employed": rng.integers(0, 25, 1000),
    "city": rng.choice(
        ["New York", "Boston", "Chicago"], 1000
    ),
    "membership": rng.choice(
        ["Basic", "Premium", "Standard"], 1000
    )
})

Path("datasets/original").mkdir(parents=True, exist_ok=True)
Path("datasets/corrupted").mkdir(parents=True, exist_ok=True)

df.to_csv("datasets/original/customers.csv", index=False)

corruptor = DataCorruptor(seed=42)
corrupted_df = corruptor.corrupt(df)

corrupted_df.to_csv(
    "datasets/corrupted/customers.csv", index=False
)

print("Original shape:", df.shape)
print("Corrupted shape:", corrupted_df.shape)

print("\nMissing values:")
print(corrupted_df.isna().sum())

print("\nDuplicate rows:")
print(corrupted_df.duplicated().sum())
