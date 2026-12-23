
import numpy as np
import pandas as pd
from enum import IntEnum


class CleaningAction(IntEnum):

    MEAN_IMPUTATION = 0
    MEDIAN_IMPUTATION = 1
    MODE_IMPUTATION = 2
    DROP_MISSING = 3
    REMOVE_DUPLICATES = 4
    CLIP_OUTLIERS = 5
    CORRECT_DTYPE = 6
    STANDARDIZE_CATEGORIES = 7
    FINISH = 8


class DataTransformer:

    def mean_imputation(self, df, column):

        df = df.copy()

        if pd.api.types.is_numeric_dtype(df[column]):

            mean = df[column].mean()

            if pd.notna(mean):
                df[column] = df[column].fillna(mean)

        return df

    def median_imputation(self, df, column):

        df = df.copy()

        if pd.api.types.is_numeric_dtype(df[column]):

            median = df[column].median()

            if pd.notna(median):
                df[column] = df[column].fillna(median)

        return df

    def mode_imputation(self, df, column):

        df = df.copy()

        mode = df[column].mode(dropna=True)

        if not mode.empty:
            df[column] = df[column].fillna(mode.iloc[0])

        return df

    def drop_missing(self, df, column):

        return df.dropna(
            subset=[column]
        ).copy()

    def remove_duplicates(self, df):

        return df.drop_duplicates().copy()

    def clip_outliers(self, df, column):

        df = df.copy()

        if not pd.api.types.is_numeric_dtype(df[column]):
            return df

        values = df[column].dropna()

        if len(values) < 4:
            return df

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr <= 0:
            return df

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        df[column] = df[column].clip(
            lower=lower,
            upper=upper
        )

        return df

    def correct_dtype(self, df, column):

        df = df.copy()

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        valid_count = df[column].notna().sum()

        if valid_count == 0:
            return df

        conversion_ratio = (
            converted.notna().sum() / valid_count
        )

        # Avoid converting genuinely categorical columns
        if conversion_ratio >= 0.9:
            df[column] = converted

        return df

    def standardize_categories(self, df, column):

        df = df.copy()

        if pd.api.types.is_numeric_dtype(df[column]):
            return df

        values = df[column].astype("string")

        normalized = values.str.strip().str.lower()

        canonical = values.str.strip().groupby(
            normalized
        ).agg(
            lambda x: x.mode().iloc[0]
        )

        df[column] = normalized.map(
            canonical
        ).astype("string")

        return df

    def apply(self, df, action, column=None):

        action = CleaningAction(action)

        operations = {
            CleaningAction.MEAN_IMPUTATION:
                self.mean_imputation,

            CleaningAction.MEDIAN_IMPUTATION:
                self.median_imputation,

            CleaningAction.MODE_IMPUTATION:
                self.mode_imputation,

            CleaningAction.DROP_MISSING:
                self.drop_missing,

            CleaningAction.CLIP_OUTLIERS:
                self.clip_outliers,

            CleaningAction.CORRECT_DTYPE:
                self.correct_dtype,

            CleaningAction.STANDARDIZE_CATEGORIES:
                self.standardize_categories,
        }

        if action == CleaningAction.FINISH:
            return df.copy()

        if action == CleaningAction.REMOVE_DUPLICATES:
            return self.remove_duplicates(df)

        if column is None or column not in df.columns:
            raise ValueError(
                "A valid target column is required."
            )

        return operations[action](df, column)
