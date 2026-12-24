import pandas as pd
import pytest

from src.models.train import split_by_target_time


def test_split_by_target_time_preserves_chronological_periods() -> None:
    data = pd.DataFrame(
        {
            "target_time": pd.date_range("2024-06-29", periods=5, freq="D"),
            "target": range(5),
        }
    )

    train, validation, test = split_by_target_time(
        data, train_end="2024-06-30", validation_end="2024-07-01"
    )

    assert train["target"].tolist() == [0, 1]
    assert validation["target"].tolist() == [2]
    assert test["target"].tolist() == [3, 4]


def test_split_by_target_time_requires_all_three_periods() -> None:
    data = pd.DataFrame(
        {"target_time": pd.to_datetime(["2024-06-30"]), "target": [1]}
    )

    with pytest.raises(ValueError, match="must all contain rows"):
        split_by_target_time(
            data, train_end="2024-06-30", validation_end="2024-12-31"
        )
