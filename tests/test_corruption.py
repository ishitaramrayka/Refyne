
import numpy as np
import pandas as pd

from cleaning.corruption import DataCorruptor


def sample_data():
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "age": rng.integers(18, 65, 100),
        "salary": rng.integers(30000, 150000, 100),
        "city": rng.choice(
            ["New York", "Boston", "Chicago"],
            100
        )
    })


def test_missing_values():

    df = sample_data()
    corruptor = DataCorruptor(seed=42)
    result = corruptor.add_missing_values(df)
    assert result.isna().sum().sum() > 0


def test_duplicates():

    df = sample_data()
    corruptor = DataCorruptor(seed=42)

    result = corruptor.add_duplicates(df, ratio=0.1)

    assert len(result) == 110
    assert result.duplicated().sum() >= 10


def test_original_preserved():
    df = sample_data()
    original = df.copy()
    corruptor = DataCorruptor(seed=42)
    corruptor.corrupt(df)
    pd.testing.assert_frame_equal(df, original)


def test_reproducibility():

    df = sample_data()
    result1 = DataCorruptor(seed=42).corrupt(df)
    result2 = DataCorruptor(seed=42).corrupt(df)
    pd.testing.assert_frame_equal(result1, result2)


def test_outliers():

    df = sample_data()
    result = DataCorruptor(seed=42).add_outliers(df)
    assert (result["salary"] != df["salary"]).sum() == 5


def test_formatting_errors():

    df = sample_data()
    result = DataCorruptor(seed=42).add_formatting_errors(df)
    assert (result["city"] != df["city"]).any()
