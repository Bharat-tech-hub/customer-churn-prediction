"""Tests for src.data.inspect_dataset using a tiny hand-built dataset."""
import pandas as pd

from src.data.inspect_dataset import (
    binary_candidates,
    blank_counts,
    id_candidates,
    numeric_like_columns,
    report,
)


def make_df() -> pd.DataFrame:
    """4 rows. id: all unique. x: numeric text, one blank, one repeat (3 distinct). y: two values."""
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "x": ["1", "2", " ", "1"],
            "y": ["u", "v", "u", "v"],
        }
    )


def test_blank_counts_finds_whitespace_only_value():
    assert blank_counts(make_df())["x"] == 1
    assert blank_counts(make_df())["y"] == 0


def test_numeric_like_columns_detects_text_numbers():
    found = numeric_like_columns(make_df())
    assert "x" in found
    assert found["x"] == {"parseable": 3, "unparseable": 0, "blank": 1}
    assert "y" not in found


def test_id_candidates_flags_unique_column_only():
    assert id_candidates(make_df()) == ["id"]


def test_binary_candidates_lists_two_valued_columns():
    assert binary_candidates(make_df()) == ["y"]


def test_report_runs_without_target_and_does_not_modify_input(capsys):
    df = make_df()
    before = df.copy()
    report(df, target=None)
    out = capsys.readouterr().out
    assert "SHAPE" in out and "rows=4" in out
    pd.testing.assert_frame_equal(df, before)
