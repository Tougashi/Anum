"""
analysis.py — Layer analisis untuk TCG Market Analytics Dashboard.

Tanggung jawab:
  - Perbandingan antar-game (drift, volatilitas, Sharpe ratio) berbasis volatility CSV
  - Plotting fungsi untuk panel komparasi
  - Plotting fungsi untuk visualisasi kualitas data (missing value & outlier)
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Konstanta warna tema dark
# ---------------------------------------------------------------------------
DARK_BG   = "#0e1117"
DARK_PANEL= "#1a1d2e"
BORDER    = "#30363d"
TEXT      = "#c9d1d9"
TITLE_CLR = "#e6edf3"

GAME_PALETTE = [
    "#58a6ff", "#3fb950", "#f78166", "#bc8cff",
    "#ffa657", "#79c0ff", "#56d364",
]


def _apply_dark_theme(ax: plt.Axes) -> None:
    ax.set_facecolor(DARK_PANEL)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TITLE_CLR)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.grid(True, alpha=0.18, color=BORDER)


def _dark_fig(*args, **kwargs) -> plt.Figure:
    fig = plt.figure(*args, **kwargs)
    fig.patch.set_facecolor(DARK_BG)
    return fig


# ===========================================================================
# PANEL 1: PERBANDINGAN ANTAR-GAME
# ===========================================================================

def game_comparison_stats(df_vol: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate statistik per game dari data volatilitas.

    Returns DataFrame dengan kolom:
      game, median_drift, median_volatility, median_sharpe,
      mean_drift, mean_volatility, mean_sharpe, n_products
    """
    agg = (
        df_vol.groupby("game")
        .agg(
            median_drift       =("drift_7d",      "median"),
            median_volatility  =("volatility_7d", "median"),
            median_sharpe      =("sharpe_ratio",  "median"),
            mean_drift         =("drift_7d",      "mean"),
            mean_volatility    =("volatility_7d", "mean"),
            mean_sharpe        =("sharpe_ratio",  "mean"),
            n_products         =("product_id",    "count"),
        )
        .reset_index()
    )
    return agg.sort_values("median_sharpe", ascending=False).reset_index(drop=True)


def plot_game_comparison(df_vol: pd.DataFrame) -> plt.Figure:
    """
    Buat 3-panel bar chart untuk perbandingan antar game:
      - Median Drift 7D
      - Median Volatility 7D
      - Median Sharpe Ratio
    """
    stats  = game_comparison_stats(df_vol)
    games  = stats["game"].tolist()
    colors = [GAME_PALETTE[i % len(GAME_PALETTE)] for i in range(len(games))]
    x      = np.arange(len(games))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor(DARK_BG)

    metrics = [
        ("median_drift",      "Median Drift 7D",       "Drift (unit desimal)"),
        ("median_volatility", "Median Volatility 7D",  "Volatility"),
        ("median_sharpe",     "Median Sharpe Ratio",   "Sharpe Ratio"),
    ]

    for ax, (col, title, ylabel) in zip(axes, metrics):
        values = stats[col].fillna(0).values
        bars   = ax.bar(x, values, color=colors, alpha=0.85, width=0.6,
                        edgecolor=BORDER, linewidth=0.6)

        # Nilai label di atas/bawah bar
        for bar, val in zip(bars, values):
            ypos = bar.get_height() if val >= 0 else bar.get_height()
            offset = 0.005 if val >= 0 else -0.015
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                ypos + offset,
                f"{val:.3f}",
                ha="center", va="bottom" if val >= 0 else "top",
                fontsize=7, color=TITLE_CLR, fontweight="600",
            )

        ax.axhline(0, color=TEXT, linewidth=0.6, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [g.replace("Magic: The Gathering", "MtG").replace("Dragon Ball Fusion World", "DB FW")
             for g in games],
            rotation=30, ha="right", fontsize=8,
        )
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        _apply_dark_theme(ax)

    fig.suptitle("Perbandingan Metrik Antar Game (Berbasis Data Volatilitas)",
                 fontsize=12, fontweight="bold", color=TITLE_CLR, y=1.02)
    fig.tight_layout()
    return fig


def plot_sharpe_scatter(df_vol: pd.DataFrame) -> plt.Figure:
    """Scatter plot: Volatility vs Sharpe Ratio, berwarna per game."""
    games   = df_vol["game"].unique()
    palette = {g: GAME_PALETTE[i % len(GAME_PALETTE)] for i, g in enumerate(games)}

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(DARK_BG)

    for game in games:
        sub = df_vol[df_vol["game"] == game]
        ax.scatter(
            sub["volatility_7d"], sub["sharpe_ratio"],
            color=palette[game], alpha=0.55, s=25, label=game,
            edgecolors="none",
        )

    ax.axhline(0, color=TEXT, linewidth=0.8, alpha=0.5, linestyle="--")
    ax.set_xlabel("Volatility 7D", fontsize=9)
    ax.set_ylabel("Sharpe Ratio", fontsize=9)
    ax.set_title("Volatility vs Sharpe Ratio (semua game)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, facecolor=DARK_PANEL, labelcolor=TEXT,
              framealpha=0.7, loc="upper right")
    _apply_dark_theme(ax)
    fig.tight_layout()
    return fig


def plot_drift_distribution(df_vol: pd.DataFrame) -> plt.Figure:
    """Histogram distribusi drift per game (overlay)."""
    games   = df_vol["game"].unique()
    palette = {g: GAME_PALETTE[i % len(GAME_PALETTE)] for i, g in enumerate(games)}

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor(DARK_BG)

    for game in games:
        sub = df_vol[df_vol["game"] == game]["drift_7d"].dropna()
        ax.hist(sub, bins=40, alpha=0.45, color=palette[game],
                label=game, density=True)

    ax.axvline(0, color=TEXT, linewidth=0.9, linestyle="--", alpha=0.6)
    ax.set_xlabel("Drift 7D", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_title("Distribusi Drift 7D per Game", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, facecolor=DARK_PANEL, labelcolor=TEXT, framealpha=0.7)
    _apply_dark_theme(ax)
    fig.tight_layout()
    return fig


# ===========================================================================
# PANEL 2: VISUALISASI KUALITAS DATA
# ===========================================================================

def plot_missing_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> plt.Figure:
    """
    Horizontal bar chart — % missing value per kolom numerik.
    """
    cols   = [c for c in numeric_cols if c in df.columns]
    pcts   = [df[c].isna().mean() * 100 for c in cols]
    colors = ["#f85149" if p > 10 else "#ffa657" if p > 5 else "#3fb950" for p in pcts]

    fig, ax = plt.subplots(figsize=(8, max(3, len(cols) * 0.55)))
    fig.patch.set_facecolor(DARK_BG)

    bars = ax.barh(cols, pcts, color=colors, alpha=0.85,
                   edgecolor=BORDER, linewidth=0.5)
    for bar, val in zip(bars, pcts):
        ax.text(
            val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", ha="left",
            fontsize=8, color=TITLE_CLR,
        )

    ax.set_xlim(0, max(max(pcts) * 1.25, 5))
    ax.set_xlabel("% Missing Value", fontsize=9)
    ax.set_title("Distribusi Missing Value per Kolom", fontsize=10, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color="#3fb950", label="Baik   (< 5%)"),
        mpatches.Patch(color="#ffa657", label="Sedang (5-10%)"),
        mpatches.Patch(color="#f85149", label="Tinggi (> 10%)"),
    ]
    ax.legend(
        handles=legend_patches,
        fontsize=7,
        facecolor=DARK_PANEL,
        labelcolor=TEXT,
        framealpha=0.7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=3,
        borderaxespad=0.0,
    )
    _apply_dark_theme(ax)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    return fig


def plot_missing_per_game(quality_df: pd.DataFrame) -> plt.Figure:
    """
    Grouped bar chart — missing % dan outlier % per game.
    """
    games = quality_df["Game"].tolist()
    x     = np.arange(len(games))
    w     = 0.35

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor(DARK_BG)

    ax.bar(x - w/2, quality_df["Missing (%)"], width=w,
           color="#58a6ff", alpha=0.85, label="Missing (%)", edgecolor=BORDER, linewidth=0.5)
    ax.bar(x + w/2, quality_df["Outlier (%)"], width=w,
           color="#f78166", alpha=0.85, label="Outlier (%)", edgecolor=BORDER, linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [g.replace("Magic: The Gathering", "MtG").replace("Dragon Ball Fusion World", "DB FW")
         for g in games],
        rotation=25, ha="right", fontsize=8,
    )
    ax.set_ylabel("Persentase (%)", fontsize=9)
    ax.set_title("Kualitas Data Market per Game", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, facecolor=DARK_PANEL, labelcolor=TEXT, framealpha=0.7)
    _apply_dark_theme(ax)
    fig.tight_layout()
    return fig


def plot_price_distribution(df: pd.DataFrame, game: str) -> plt.Figure:
    """
    Boxplot + strip harga pasar per game. Bila game='__ALL__', tampilkan semua game.
    """
    if game == "__ALL__":
        data = df[["game", "market_price"]].dropna()
    else:
        data = df[df["game"] == game][["game", "market_price"]].dropna()

    games   = data["game"].unique()
    palette = {g: GAME_PALETTE[i % len(GAME_PALETTE)] for i, g in enumerate(games)}

    fig, ax = plt.subplots(figsize=(max(7, len(games)*1.2), 5))
    fig.patch.set_facecolor(DARK_BG)

    bp_data  = [data[data["game"] == g]["market_price"].values for g in games]
    bp       = ax.boxplot(
        bp_data, patch_artist=True, notch=False,
        medianprops=dict(color="#f85149", linewidth=2),
        whiskerprops=dict(color=TEXT, linewidth=1),
        capprops=dict(color=TEXT, linewidth=1),
        flierprops=dict(marker="o", markersize=2, alpha=0.3, linestyle="none"),
    )
    for patch, g in zip(bp["boxes"], games):
        patch.set_facecolor(palette[g])
        patch.set_alpha(0.6)

    # Overlay strip
    for i, (g, grp) in enumerate(zip(games, bp_data)):
        jitter = np.random.default_rng(i).uniform(-0.18, 0.18, size=len(grp))
        ax.scatter(np.full(len(grp), i+1) + jitter, grp,
                   color=palette[g], alpha=0.25, s=6, edgecolors="none", zorder=2)

    ax.set_xticks(range(1, len(games)+1))
    ax.set_xticklabels(
        [g.replace("Magic: The Gathering", "MtG").replace("Dragon Ball Fusion World", "DB FW")
         for g in games],
        rotation=20, ha="right", fontsize=8,
    )
    ax.set_ylabel("Harga Pasar (USD)", fontsize=9)
    ax.set_title("Distribusi Harga Pasar", fontsize=10, fontweight="bold")
    _apply_dark_theme(ax)
    fig.tight_layout()
    return fig


def plot_outlier_scatter(df: pd.DataFrame, game: str) -> plt.Figure:
    """Scatter harga asli dengan outlier disorot merah per game."""
    sub = df[df["game"] == game]["market_price"].dropna().reset_index(drop=True)

    if len(sub) == 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        fig.patch.set_facecolor(DARK_BG)
        ax.text(0.5, 0.5, "Tidak ada data.", ha="center", va="center",
                color=TEXT, transform=ax.transAxes)
        _apply_dark_theme(ax)
        return fig

    q1, q3 = np.percentile(sub, 25), np.percentile(sub, 75)
    iqr    = q3 - q1
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    is_out = (sub < lo) | (sub > hi)

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor(DARK_BG)

    ax.scatter(sub.index[~is_out], sub[~is_out], color="#58a6ff", s=10,
               alpha=0.5, label="Normal", edgecolors="none")
    ax.scatter(sub.index[is_out],  sub[is_out],  color="#f85149", s=22,
               alpha=0.85, label=f"Outlier ({is_out.sum()})", zorder=3, edgecolors="none")
    ax.axhline(hi, color="#ffa657", linewidth=1, linestyle="--", alpha=0.7, label=f"Upper fence ({hi:.2f})")
    ax.axhline(lo, color="#ffa657", linewidth=1, linestyle=":",  alpha=0.7, label=f"Lower fence ({lo:.2f})")

    ax.set_xlabel("Indeks Baris", fontsize=9)
    ax.set_ylabel("Harga Pasar (USD)", fontsize=9)
    ax.set_title(f"Outlier Detection — {game}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, facecolor=DARK_PANEL, labelcolor=TEXT, framealpha=0.7)
    _apply_dark_theme(ax)
    fig.tight_layout()
    return fig
