import pandas as pd
import pytest

from src.preprocessing import clean_text, load_conversations


def test_clean_text_collapses_whitespace():
    assert clean_text("  hello \n\t world  ") == "hello world"


def test_clean_text_rejects_non_strings():
    with pytest.raises(TypeError):
        clean_text(None)


def test_load_conversations_cleans_text(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame({"conversation_id": ["a"], "text": ["  hi   there "]}).to_csv(path, index=False)
    df = load_conversations(path)
    assert df.loc[0, "text"] == "hi there"


def test_load_conversations_requires_columns(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame({"text": ["hi"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="conversation_id"):
        load_conversations(path)


def test_sample_data_loads():
    df = load_conversations("data/sample_conversations.csv")
    assert {"conversation_id", "text", "topic_id"} <= set(df.columns)
    assert len(df) > 0
