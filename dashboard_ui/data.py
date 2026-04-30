"""
data.py — Layer akses data untuk TCG Market Analytics Dashboard.

Tanggung jawab:
  - Caching DataFrame dari CSV
  - Kalkulasi metrik kualitas data (missing, outlier, distribusi)
  - Fungsi filter (game, rarity, pencarian produk)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
MARKET_FILE = "tcg_market_data.csv"
VOLATILITY_FILE = "tcg_volatility_stats.csv"

MARKET_DISPLAY_COLS = [
    "product_id", "name", "game", "rarity",
    "market_price", "low_price", "mid_price", "high_price", "price_date",
]
VOLATILITY_DISPLAY_COLS = [
    "product_id", "name", "game",
    "drift_7d", "volatility_7d", "last_price", "sharpe_ratio",
]


# ---------------------------------------------------------------------------
# Loaders (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_market(filepath: str = MARKET_FILE) -> pd.DataFrame:
    """Muat dan bersihkan data market TCG."""
    df = pd.read_csv(filepath)
    df["market_price"] = pd.to_numeric(df["market_price"], errors="coerce")
    df["low_price"]    = pd.to_numeric(df["low_price"],    errors="coerce")
    df["mid_price"]    = pd.to_numeric(df["mid_price"],    errors="coerce")
    df["high_price"]   = pd.to_numeric(df["high_price"],   errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_volatility(filepath: str = VOLATILITY_FILE) -> pd.DataFrame:
    """Muat data volatilitas/sharpe ratio TCG."""
    df = pd.read_csv(filepath)
    for col in ["drift_7d", "volatility_7d", "last_price", "sharpe_ratio"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------

def game_options(df: pd.DataFrame) -> list[str]:
    return sorted(df["game"].dropna().unique().tolist())


def rarity_options(df: pd.DataFrame, game: str | None = None) -> list[str]:
    """Kembalikan daftar rarity unik (opsional difilter per game)."""
    sub = df if game is None else df[df["game"] == game]
    opts = sub["rarity"].dropna().unique().tolist()
    # rarity bisa berupa float (NaN) atau string
    opts = [str(r) for r in opts if str(r) not in ("nan", "")]
    return sorted(set(opts))


def filter_market(
    df: pd.DataFrame,
    game: str,
    rarity: str | None = None,
    search: str = "",
) -> pd.DataFrame:
    """Filter df market berdasarkan game, rarity, dan keyword pencarian nama."""
    result = df[df["game"] == game].copy().reset_index(drop=True)
    if rarity and rarity != "Semua":
        result = result[result["rarity"].astype(str) == rarity]
    if search.strip():
        mask = result["name"].str.contains(search.strip(), case=False, na=False)
        result = result[mask]
    return result


def filter_volatility(df: pd.DataFrame, game: str) -> pd.DataFrame:
    return df[df["game"] == game].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Data quality metrics
# ---------------------------------------------------------------------------

def compute_data_quality(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    """
    Hitung metrik kualitas data untuk kolom numerik yang diberikan.

    Returns:
    --------
    dict berisi:
      - missing_counts  : Series  (jumlah NaN per kolom)
      - missing_pct     : Series  (% NaN per kolom)
      - outlier_counts  : Series  (jumlah outlier IQR per kolom)
      - outlier_pct     : Series  (% outlier per kolom)
      - iqr_bounds      : dict    {col: (lower, upper)}
      - total_rows      : int
    """
    cols = [c for c in numeric_cols if c in df.columns]
    total = len(df)

    missing_counts = df[cols].isna().sum()
    missing_pct    = missing_counts / total * 100

    outlier_counts: dict = {}
    outlier_pct_d: dict  = {}
    iqr_bounds: dict     = {}

    for col in cols:
        series = df[col].dropna()
        if len(series) == 0:
            outlier_counts[col] = 0
            outlier_pct_d[col]  = 0.0
            iqr_bounds[col]     = (np.nan, np.nan)
            continue
        q1, q3 = np.percentile(series, 25), np.percentile(series, 75)
        iqr    = q3 - q1
        lower  = q1 - 1.5 * iqr
        upper  = q3 + 1.5 * iqr
        n_out  = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_counts[col] = n_out
        outlier_pct_d[col]  = n_out / total * 100
        iqr_bounds[col]     = (lower, upper)

    return {
        "missing_counts":  missing_counts,
        "missing_pct":     missing_pct,
        "outlier_counts":  pd.Series(outlier_counts),
        "outlier_pct":     pd.Series(outlier_pct_d),
        "iqr_bounds":      iqr_bounds,
        "total_rows":      total,
    }


def per_game_quality_summary(df: pd.DataFrame, price_col: str = "market_price") -> pd.DataFrame:
    """Ringkasan kualitas data per game (missing % + outlier %)."""
    rows = []
    for game, grp in df.groupby("game"):
        total = len(grp)
        miss  = grp[price_col].isna().mean() * 100
        series = grp[price_col].dropna()
        if len(series) >= 4:
            q1, q3 = np.percentile(series, 25), np.percentile(series, 75)
            iqr    = q3 - q1
            n_out  = int(((series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)).sum())
            out_p  = n_out / total * 100
        else:
            n_out, out_p = 0, 0.0
        rows.append({
            "Game": game,
            "Total Baris": total,
            "Missing (%)": round(miss, 2),
            "Outlier (%)": round(out_p, 2),
        })
    return pd.DataFrame(rows).sort_values("Game").reset_index(drop=True)
