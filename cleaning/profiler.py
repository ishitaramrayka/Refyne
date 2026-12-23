
import numpy as np
import pandas as pd


class DataProfiler:

    def __init__(self):
        pass

    def missing_ratio(self, series):

        if len(series) == 0:
            return 0.0

        return float(series.isna().mean())
    def unique_ratio(self, series):

        if len(series) == 0:
            return 0.0

        return float(
            series.nunique(dropna=True) / len(series)
        )

    def outlier_ratio(self, series):

        if not pd.api.types.is_numeric_dtype(series):
            return 0.0

        values = series.dropna()

        if len(values) < 4:
            return 0.0

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = (
            (values < lower) |
            (values > upper)
        )

        return float(outliers.mean())

    def formatting_ratio(self, series):

        if pd.api.types.is_numeric_dtype(series):
            return 0.0

        values = series.dropna().astype(str)

        if len(values) == 0:
            return 0.0

        normalized = values.str.strip().str.lower()

        canonical = values.groupby(normalized).agg(
            lambda x: x.mode().iloc[0]
        )

        expected = normalized.map(canonical)

        inconsistent = (
            (values != expected) |
            (values != values.str.strip())
        )

        return float(inconsistent.mean())

    def profile_column(self, series):

        is_numeric = pd.api.types.is_numeric_dtype(
            series
        )

        skewness = 0.0

        if is_numeric:

            skewness = series.skew()

            if not np.isfinite(skewness):
                skewness = 0.0

        return {
            "dtype": str(series.dtype),
            "is_numeric": int(is_numeric),
            "missing_ratio": self.missing_ratio(series),
            "unique_ratio": self.unique_ratio(series),
            "outlier_ratio": self.outlier_ratio(series),
            "formatting_ratio": self.formatting_ratio(series),
            "skewness": float(skewness)
        }

    def profile_dataset(self, df):

        columns = {}

        for col in df.columns:
            columns[col] = self.profile_column(df[col])

        num_rows, num_columns = df.shape

        missing_ratio = (
            float(df.isna().to_numpy().mean())
            if df.size > 0
            else 0.0
        )

        duplicate_ratio = (
            float(df.duplicated().mean())
            if num_rows > 0
            else 0.0
        )

        numeric_ratio = (
            len(df.select_dtypes(include=np.number).columns)
            / num_columns
            if num_columns > 0
            else 0.0
        )

        mean_outlier_ratio = (
            float(np.mean([
                col["outlier_ratio"]
                for col in columns.values()
            ]))
            if columns
            else 0.0
        )

        return {
            "num_rows": num_rows,
            "num_columns": num_columns,
            "missing_ratio": missing_ratio,
            "duplicate_ratio": duplicate_ratio,
            "numeric_ratio": numeric_ratio,
            "mean_outlier_ratio": mean_outlier_ratio,
            "columns": columns
        }
