"""Load the ULB / Worldline credit card fraud dataset and build a chronological split."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "creditcard.csv"
PCA_COLS = [f"V{i}" for i in range(1, 29)]
DAY = 86400.0


def download(path: Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, path)
    return path


def load(path: Path = DEFAULT_PATH, drop_duplicates: bool = True) -> pd.DataFrame:
    """Read the CSV sorted by time. Exact duplicate rows are dropped: a copy of a row in two
    different splits would let a model memorise it."""
    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates()
    return df.sort_values("Time", kind="mergesort").reset_index(drop=True)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """V1..V28 (already PCA-anonymised), log amount and the time of day as sin/cos.

    The raw Time column is deliberately left out: it counts seconds since the first transaction,
    so a model could only use it to memorise the two days it saw.
    """
    out = df[PCA_COLS].copy()
    out["log_amount"] = np.log1p(df["Amount"])
    tod = 2 * np.pi * (df["Time"] % DAY) / DAY
    out["tod_sin"] = np.sin(tod)
    out["tod_cos"] = np.cos(tod)
    return out


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Split:
    """Oldest 60% of transactions train, the next 20% validate, the newest 20% test."""
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return Split(df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy())
