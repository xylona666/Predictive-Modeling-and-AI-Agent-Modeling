"""Input loading and text cleaning helpers."""

from pathlib import Path
import re

import pandas as pd


REQUIRED_COLUMNS = {"conversation_id", "text"}


def clean_text(text: str) -> str:
    """Trim text and collapse runs of whitespace into a single space."""
    if not isinstance(text, str):
        raise TypeError("Conversation text must be a string.")
    return re.sub(r"\s+", " ", text).strip()


def load_conversations(path: str | Path) -> pd.DataFrame:
    """Load a conversation CSV and return a copy with normalized text."""
    conversations = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(conversations.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Conversation CSV is missing required columns: {missing}")

    conversations = conversations.copy()
    if conversations["text"].isna().any():
        raise ValueError("Conversation CSV contains missing values in the 'text' column.")
    conversations["text"] = conversations["text"].map(clean_text)
    return conversations
