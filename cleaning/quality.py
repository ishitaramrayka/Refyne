
import numpy as np
import pandas as pd

from cleaning.profiler import DataProfiler


class DataQualityEvaluator:

    def __init__(
        self,
        quality_weight=10.0,
        information_loss_weight=5.0,
        modification_weight=2.0,
        action_cost=0.05,
        noop_penalty=0.1
    ):

        self.profiler = DataProfiler()

        self.quality_weight = quality_weight
        self.information_loss_weight = information_loss_weight
        self.modification_weight = modification_weight
        self.action_cost = action_cost
        self.noop_penalty = noop_penalty

        self.weights = {
            "completeness": 0.35,
            "uniqueness": 0.25,
            "consistency": 0.20,
            "validity": 0.20
        }

    def evaluate(self, df):

        if df.empty:
            return {
                "completeness": 0.0,
                "uniqueness": 0.0,
                "consistency": 0.0,
                "validity": 0.0,
                "quality_score": 0.0
            }

        profile = self.profiler.profile_dataset(df)

        column_profiles = list(
            profile["columns"].values()
        )

        categorical_columns = [
            col for col in column_profiles
            if not col["is_numeric"]
        ]

        numerical_columns = [
            col for col in column_profiles
            if col["is_numeric"]
        ]

        formatting_ratio = (
            np.mean([
                col["formatting_ratio"]
                for col in categorical_columns
            ])
            if categorical_columns
            else 0.0
        )

        outlier_ratio = (
            np.mean([
                col["outlier_ratio"]
                for col in numerical_columns
            ])
            if numerical_columns
            else 0.0
        )

        scores = {
            "completeness":
                1.0 - profile["missing_ratio"],

            "uniqueness":
                1.0 - profile["duplicate_ratio"],

            "consistency":
                1.0 - formatting_ratio,

            "validity":
                1.0 - outlier_ratio
        }

        quality_score = sum(
            self.weights[key] * scores[key]
            for key in scores
        )

        scores["quality_score"] = quality_score

        return {
            key: float(value)
            for key, value in scores.items()
        }

    def information_loss(self, before, after):

        if len(before) == 0:
            return 0.0

        unique_before = len(
            before.drop_duplicates()
        )

        unique_after = len(
            after.drop_duplicates()
        )

        rows_removed = max(
            0, len(before) - len(after)
        )

        unique_rows_lost = max(
            0, unique_before - unique_after
        )

        # Removing exact duplicates is not penalized.
        loss = min(
            rows_removed,
            unique_rows_lost
        )

        return float(loss / len(before))

    def modification_ratio(self, before, after):

        if before.empty:
            return 0.0

        common_rows = before.index.intersection(
            after.index
        )

        common_columns = before.columns.intersection(
            after.columns
        )

        original = before.loc[
            common_rows, common_columns
        ]

        updated = after.loc[
            common_rows, common_columns
        ]

        # Ignore values that were originally missing.
        observed = original.notna()

        same = original.astype(object).eq(
            updated.astype(object)
        ).fillna(False)

        changes = observed & ~same

        total_observed = before.notna().sum().sum()

        if total_observed == 0:
            return 0.0

        return float(
            changes.sum().sum() / total_observed
        )

    def calculate_reward(self, before, after):

        quality_before = self.evaluate(before)
        quality_after = self.evaluate(after)

        improvement = (
            quality_after["quality_score"]
            - quality_before["quality_score"]
        )

        loss = self.information_loss(
            before, after
        )

        modifications = self.modification_ratio(
            before, after
        )

        is_noop = before.equals(after)

        reward = (
            self.quality_weight * improvement
            - self.information_loss_weight * loss
            - self.modification_weight * modifications
            - self.action_cost
        )

        if is_noop:
            reward -= self.noop_penalty

        return float(reward), {
            "quality_before":
                quality_before["quality_score"],

            "quality_after":
                quality_after["quality_score"],

            "quality_improvement": improvement,

            "information_loss": loss,

            "modification_ratio": modifications,

            "is_noop": is_noop,

            "reward": float(reward)
        }
