"""
ingestion.py

Reads Excel datasets and prepares text for:
- intent classification (text_clean)
- entity extraction (optional excel_* fallbacks)
"""

import os
from typing import Tuple  #kept for compatibility even if unused
import pandas as pd

EXPECTED_COLUMNS = {"id", "text"}


def read_excel(path: str) -> pd.DataFrame:
    #Load a .xlsx file and enforce required columns (id, text)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [c.strip() for c in df.columns]

    if not EXPECTED_COLUMNS.issubset(df.columns):
        raise ValueError(
            f"Missing required columns. Expected at least {EXPECTED_COLUMNS}, "
            f"but found: {list(df.columns)}"
        )

    #Drop rows without message text (cannot be processed)
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    return df


def preprocess_texts(df: pd.DataFrame) -> pd.DataFrame:
    #Add text_clean, optionally preserve structured columns as excel_* fallbacks
    df = df.copy()
    df["text_clean"] = df["text"].astype(str).str.strip().str.lower()

    for col in ("module", "groups", "times", "rooms"):
        if col in df.columns:
            df[f"excel_{col}"] = df[col].astype(str).str.strip()

    return df


def ingest_all_from_folder(folder: str) -> pd.DataFrame:
    #Read & preprocess all .xlsx files in a folder and concatenate them
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".xlsx")]
    dfs = [preprocess_texts(read_excel(f)) for f in files]

    if not dfs:
        raise RuntimeError(f"No .xlsx files found in directory: {folder}")

    return pd.concat(dfs, ignore_index=True)
