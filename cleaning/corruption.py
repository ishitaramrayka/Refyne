
import numpy as np
import pandas as pd


class DataCorruptor:

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def add_missing_values(self, df, ratio=0.1):
        df = df.copy()
        mask = self.rng.random(df.shape) < ratio
        df = df.mask(mask)
        return df

    def add_duplicates(self, df, ratio=0.1):
        df = df.copy()
        num_duplicates = int(len(df) * ratio)
        if num_duplicates == 0:
            return df
        indices = self.rng.choice(
            len(df),
            size=num_duplicates,
            replace=True
        )
        duplicates = df.iloc[indices].copy()
        df = pd.concat(
            [df, duplicates],
            ignore_index=True
        )
        return df

    def add_outliers(self, df, ratio=0.05, scale=5):
        df = df.copy()
        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns
        for col in numeric_cols:
            valid_indices = np.flatnonzero(
                df[col].notna().to_numpy()
            )
            num_outliers = int(
                len(valid_indices) * ratio
            )
            if num_outliers == 0:
                continue
            indices = self.rng.choice(
                valid_indices,
                size=num_outliers,
                replace=False
            )
            std = df[col].std()
            if not np.isfinite(std) or std == 0:
                continue
            direction = self.rng.choice(
                [-1, 1],
                size=num_outliers
            )
            df[col] = df[col].astype(float)
            col_idx = df.columns.get_loc(col)
            df.iloc[indices, col_idx] += (
                direction * scale * std
            )

        return df

    def add_formatting_errors(self, df, ratio=0.1):
        df = df.copy()

        categorical_cols = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns

        for col in categorical_cols:
            df[col] = df[col].astype(object)
            valid_indices = np.flatnonzero(
                df[col].notna().to_numpy()
            )
            num_errors = int(
                len(valid_indices) * ratio
            )

            if num_errors == 0:
                continue

            indices = self.rng.choice(
                valid_indices,
                size=num_errors,
                replace=False
            )

            for idx in indices:

                col_idx = df.columns.get_loc(col)
                value = df.iloc[idx, col_idx]

                if not isinstance(value, str):
                    continue

                operation = self.rng.choice(
                    ["uppercase", "lowercase", "spaces"]
                )
                if operation == "uppercase":
                    value = value.upper()
                elif operation == "lowercase":
                    value = value.lower()
                else:
                    value = f" {value} "
                df.iloc[idx, col_idx] = value

        return df

    def corrupt(
        self,
        df,
        missing_ratio=0.1,
        duplicate_ratio=0.1,
        outlier_ratio=0.05,
        formatting_ratio=0.1
    ):

        for ratio in [
            missing_ratio,
            duplicate_ratio,
            outlier_ratio,
            formatting_ratio
        ]:
            if not 0 <= ratio <= 1:
                raise ValueError(
                    "Corruption ratios must be between 0 and 1."
                )

        corrupted_df = df.copy()

        corrupted_df = self.add_missing_values(
            corrupted_df,
            missing_ratio
        )
        corrupted_df = self.add_outliers(
            corrupted_df,
            outlier_ratio
        )
        corrupted_df = self.add_formatting_errors(
            corrupted_df,
            formatting_ratio
        )
        corrupted_df = self.add_duplicates(
            corrupted_df,
            duplicate_ratio
        )
        return corrupted_df
