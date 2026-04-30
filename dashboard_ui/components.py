"""
components.py — Komponen UI reusable untuk TCG Market Analytics Dashboard.

Tanggung jawab:
  - Sidebar (parameter analisis + filter)
  - Panel ringkasan dataset overview
  - Panel perbandingan game
  - Panel kualitas data
  - Panel analisis numerik (interpolasi + regresi)
  - Helper rendering tabel & metric cards
"""

from __future__ import annotations

import math
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard_ui.analysis import (
    game_comparison_stats,
    plot_drift_distribution,
    plot_game_comparison,
    plot_missing_heatmap,
    plot_missing_per_game,
    plot_outlier_scatter,
    plot_price_distribution,
    plot_sharpe_scatter,
)
from dashboard_ui.data import (
    MARKET_DISPLAY_COLS,
    VOLATILITY_DISPLAY_COLS,
    compute_data_quality,
    filter_market,
    filter_volatility,
    game_options,
    per_game_quality_summary,
    rarity_options,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _close(fig: plt.Figure) -> None:
    plt.close(fig)


def _render_paginated_table(df: pd.DataFrame, key: str, page_size: int = 10) -> None:
    """Render tabel dengan pagination 10 baris tanpa scroll vertikal."""
    total_rows = len(df)
    total_pages = max(1, math.ceil(total_rows / page_size))
    page_key = f"{key}_page"

    if page_key not in st.session_state:
        st.session_state[page_key] = 1

    current_page = int(st.session_state[page_key])
    current_page = max(1, min(current_page, total_pages))
    st.session_state[page_key] = current_page

    nav1, nav2, nav3 = st.columns([1, 1, 4])
    with nav1:
        if st.button("◀ Prev", key=f"{key}_prev", disabled=(current_page <= 1)):
            st.session_state[page_key] = current_page - 1
            st.rerun()
    with nav2:
        if st.button("Next ▶", key=f"{key}_next", disabled=(current_page >= total_pages)):
            st.session_state[page_key] = current_page + 1
            st.rerun()
    with nav3:
        start = (current_page - 1) * page_size + 1 if total_rows else 0
        end = min(current_page * page_size, total_rows)
        st.caption(f"Halaman {current_page}/{total_pages} · Menampilkan {start}-{end} dari {total_rows} baris")

    start_idx = (current_page - 1) * page_size
    page_df = df.iloc[start_idx:start_idx + page_size].reset_index(drop=True)
    st.table(page_df)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

def render_sidebar(
    df_market: pd.DataFrame,
) -> tuple[str, str | None, str, int, int, bool]:
    """
    Render sidebar dan kembalikan:
      selected_game, selected_rarity, search_query,
      poly_degree, missing_pct, run_analysis
    """
    with st.sidebar:
        st.markdown("## :material/tune: Parameter Analisis")

        selected_game = st.selectbox(
            "Game atau kartu",
            options=game_options(df_market),
            index=0,
        )

        rarities = rarity_options(df_market, selected_game)
        if rarities:
            rarity_opts = ["Semua"] + rarities
            selected_rarity = st.selectbox("Filter Rarity", options=rarity_opts, index=0)
            if selected_rarity == "Semua":
                selected_rarity = None
        else:
            st.caption("Kolom rarity kosong untuk game ini.")
            selected_rarity = None

        search_query = st.text_input(
            "Cari nama produk",
            placeholder="Contoh: Pikachu, Dark Magician …",
        )

        st.divider()

        poly_degree = st.slider(
            "Derajat polinomial",
            min_value=1, max_value=5, value=3,
        )
        missing_pct = st.slider(
            "Simulasi missing value (%)",
            min_value=0, max_value=50, value=20, step=5,
        )

        st.divider()

        run_analysis = st.button(
            "Jalankan Komputasi",
            type="primary",
            icon=":material/play_arrow:",
            use_container_width=True,
        )

    return selected_game, selected_rarity, search_query, poly_degree, missing_pct, run_analysis


# ---------------------------------------------------------------------------
# DATASET OVERVIEW
# ---------------------------------------------------------------------------

def render_dataset_overview(
    df_market: pd.DataFrame,
    df_volatility: pd.DataFrame,
) -> None:
    market_games      = df_market["game"].nunique()
    market_missing    = df_market["market_price"].isna().mean() * 100
    vol_rows          = len(df_volatility)

    st.subheader("Ringkasan Data Tersedia")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris Market Data",   f"{len(df_market):,}")
    c2.metric("Baris Volatilitas",   f"{vol_rows:,}")
    c3.metric("Kategori Game",       str(market_games))
    c4.metric("Missing Market Price", f"{market_missing:.1f}%")

    safe_market_cols = [c for c in MARKET_DISPLAY_COLS if c in df_market.columns]
    st.markdown("**Market Data**")
    _render_paginated_table(df_market[safe_market_cols], key="overview_market", page_size=10)

    safe_vol_cols = [c for c in VOLATILITY_DISPLAY_COLS if c in df_volatility.columns]
    st.markdown("**Volatility Data**")
    _render_paginated_table(df_volatility[safe_vol_cols], key="overview_volatility", page_size=10)


# ---------------------------------------------------------------------------
# PANEL PERBANDINGAN GAME
# ---------------------------------------------------------------------------

def render_game_comparison(df_volatility: pd.DataFrame) -> None:
    """Render panel perbandingan antar game berdasarkan volatility CSV."""
    st.subheader(":material/compare: Perbandingan Antar Game")
    st.caption(
        "Metrik dihitung dari data volatilitas 7 hari. "
        "Sharpe Ratio positif menunjukkan drift yang lebih tinggi dari risikonya."
    )

    # Tabel ringkasan
    stats = game_comparison_stats(df_volatility)
    display_stats = stats.copy()
    display_stats.columns = [
        "Game", "Median Drift", "Median Volatility", "Median Sharpe",
        "Mean Drift", "Mean Volatility", "Mean Sharpe", "Jumlah Produk",
    ]
    for col in ["Median Drift", "Median Volatility", "Median Sharpe", "Mean Drift", "Mean Volatility", "Mean Sharpe"]:
        if col in display_stats.columns:
            display_stats[col] = display_stats[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    _render_paginated_table(display_stats, key="comparison_stats", page_size=10)

    # Bar chart perbandingan
    st.markdown("#### Visualisasi Perbandingan")
    fig_bar = plot_game_comparison(df_volatility)
    st.pyplot(fig_bar, use_container_width=True)
    _close(fig_bar)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Distribusi Drift 7D per Game**")
        fig_drift = plot_drift_distribution(df_volatility)
        st.pyplot(fig_drift, use_container_width=True)
        _close(fig_drift)

    with col2:
        st.markdown("**Volatility vs Sharpe Ratio (Scatter)**")
        fig_scatter = plot_sharpe_scatter(df_volatility)
        st.pyplot(fig_scatter, use_container_width=True)
        _close(fig_scatter)


# ---------------------------------------------------------------------------
# PANEL KUALITAS DATA
# ---------------------------------------------------------------------------

def render_data_quality(
    df_market: pd.DataFrame,
    selected_game: str,
) -> None:
    """Render panel visualisasi kualitas data."""
    st.subheader(":material/health_metrics: Visualisasi Kualitas Data")
    st.caption(
        "Distribusi missing value dan outlier dideteksi menggunakan metode IQR (1.5× IQR fence)."
    )

    # Missing value per kolom numerik
    numeric_cols = ["market_price", "low_price", "mid_price", "high_price"]
    quality      = compute_data_quality(df_market, numeric_cols)

    qa1, qa2, qa3, qa4 = st.columns(4)
    qa1.metric("Total Baris",     f"{quality['total_rows']:,}")
    qa2.metric("Missing market_price", f"{quality['missing_pct']['market_price']:.1f}%")
    qa3.metric("Outlier market_price", f"{quality['outlier_pct'].get('market_price', 0):.1f}%")
    qa4.metric("Missing mid_price",    f"{quality['missing_pct'].get('mid_price', 0):.1f}%")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Missing Value per Kolom (Seluruh Dataset)**")
        fig_miss = plot_missing_heatmap(df_market, numeric_cols)
        st.pyplot(fig_miss, use_container_width=True)
        _close(fig_miss)

    with col2:
        st.markdown("**Kualitas Data Market per Game**")
        quality_df = per_game_quality_summary(df_market, "market_price")
        fig_gq     = plot_missing_per_game(quality_df)
        st.pyplot(fig_gq, use_container_width=True)
        _close(fig_gq)

    st.markdown("---")
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("**Distribusi Harga Pasar Boxplot (semua game)**")
        fig_box = plot_price_distribution(df_market, "__ALL__")
        st.pyplot(fig_box, use_container_width=True)
        _close(fig_box)

    with col4:
        st.markdown(f"**Outlier Detection {selected_game}**")
        fig_out = plot_outlier_scatter(df_market, selected_game)
        st.pyplot(fig_out, use_container_width=True)
        _close(fig_out)

    quality_df = per_game_quality_summary(df_market, "market_price")
    _render_paginated_table(quality_df, key="quality_per_game", page_size=10)


# ---------------------------------------------------------------------------
# PANEL FILTER & PENCARIAN PRODUK
# ---------------------------------------------------------------------------

def render_product_explorer(
    df_market: pd.DataFrame,
    df_volatility: pd.DataFrame,
    selected_game: str,
    selected_rarity: str | None,
    search_query: str,
) -> None:
    """Render panel pencarian dan eksplorasi produk."""
    st.subheader(":material/search: Eksplorasi Produk")

    df_filtered = filter_market(df_market, selected_game, selected_rarity, search_query)

    info_cols = st.columns(3)
    info_cols[0].metric("Produk Ditemukan", f"{len(df_filtered):,}")
    price_valid = df_filtered["market_price"].dropna()
    info_cols[1].metric("Harga Median",
                        f"${price_valid.median():.2f}" if len(price_valid) else "N/A")
    info_cols[2].metric("Harga Tertinggi",
                        f"${price_valid.max():.2f}" if len(price_valid) else "N/A")

    if df_filtered.empty:
        st.info("Tidak ada produk yang cocok dengan filter saat ini.", icon=":material/info:")
        return

    safe_cols = [c for c in MARKET_DISPLAY_COLS if c in df_filtered.columns]
    _render_paginated_table(
        df_filtered[safe_cols].sort_values("market_price", ascending=False, na_position="last"),
        key="explorer_filtered",
        page_size=10,
    )

    # Merge dengan volatility bila ada
    df_vol_game = filter_volatility(df_volatility, selected_game)
    if not df_vol_game.empty and not df_filtered.empty:
        merged = df_filtered[["product_id", "name", "market_price"]].merge(
            df_vol_game[["product_id", "drift_7d", "volatility_7d", "sharpe_ratio"]],
            on="product_id", how="inner",
        )
        if not merged.empty:
            st.markdown("**Produk dengan data volatilitas tersedia**")
            _render_paginated_table(
                merged.sort_values("sharpe_ratio", ascending=False, na_position="last"),
                key="explorer_merged",
                page_size=10,
            )

    export_filtered = df_filtered[safe_cols].copy()
    csv = export_filtered.to_csv(index=False).encode("utf-8")
    st.caption(f"Export ini berisi semua baris hasil filter: **{len(export_filtered)}** baris (tidak mengikuti pagination).")
    st.download_button(
        ":material/download: Unduh Hasil Filter (CSV)",
        data=csv,
        file_name=f"tcg_filter_{selected_game.replace(' ', '_').lower()}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# PANEL ANALISIS NUMERIK (interpolasi + regresi)
# ---------------------------------------------------------------------------

def render_numerical_analysis(
    results: dict,
    summary: dict,
    selected_game: str,
    poly_degree: int,
) -> None:
    """Render hasil analisis numerik (interpolasi Newton + regresi polinomial)."""
    st.subheader(":material/monitoring: Ikhtisar Model Numerik")

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Derajat Polinomial", f"Orde {summary['polynomial_degree']}")
    mc2.metric("RMSE",               f"{summary['rmse']:.4f}")
    mc3.metric("R² (R-Squared)",     f"{summary['r_squared']:.4f}")

    vc1, vc2 = st.columns(2)
    with vc1:
        st.markdown("**:material/show_chart: Rekonstruksi Data (Interpolasi)**")
        st.pyplot(results["fig_interpolation"], use_container_width=True)
        _close(results["fig_interpolation"])

    with vc2:
        st.markdown("**:material/analytics: Tren Regresi Polinomial**")
        st.pyplot(results["fig_regression"], use_container_width=True)
        _close(results["fig_regression"])

    raw_cols = [
        c for c in [
            "product_id", "name", "game", "rarity",
            "market_price", "low_price", "mid_price", "high_price", "price_date",
        ]
        if c in results["source_df"].columns
    ]
    st.markdown("**Data mentah terfilter**")
    _render_paginated_table(results["source_df"][raw_cols], key="numeric_raw", page_size=10)

    st.markdown("---")

    st.markdown("**Data terkomputasi**")
    out = results["output_df"].copy()
    # Biar sesuai format laporan: Hari ke-n dimulai dari 1
    if "Index" in out.columns:
        out["Hari ke-n"] = out["Index"] + 1
        preferred_cols = [
            "Hari ke-n",
            "Harga Asli",
            "Harga Terinterpolasi",
            "Harga + Missing Sim.",
            "Harga Regresi (Fit)",
            "Residual",
            "Titik Interpolasi",
            "Index",
        ]
        out = out[[c for c in preferred_cols if c in out.columns]]
    out["Titik Interpolasi"] = out["Titik Interpolasi"].map({True: "Ya", False: "Tidak"})
    for col in ["Hari ke-n", "Harga Asli", "Harga + Missing Sim.", "Harga Terinterpolasi", "Harga Regresi (Fit)", "Residual"]:
        if col in out.columns:
            if col == "Hari ke-n":
                out[col] = out[col].map(lambda x: f"{x:.0f}" if pd.notna(x) else "")
            else:
                out[col] = out[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    _render_paginated_table(out, key="numeric_computed", page_size=10)

    export_full = results["output_df"].copy()
    csv = export_full.to_csv(index=False).encode("utf-8")
    st.caption(f"Export ini berisi semua baris komputasi: **{len(export_full)}** baris (tidak mengikuti pagination).")
    st.download_button(
        "Unduh Hasil CSV",
        data=csv,
        file_name=f"tcg_analysis_{selected_game.replace(' ', '_').lower()}_deg{poly_degree}.csv",
        mime="text/csv",
    )

    # Kesimpulan otomatis
    r2, rmse_val = summary["r_squared"], summary["rmse"]
    mean_p = summary["mean_price"]
    rmse_rel = rmse_val / mean_p * 100 if mean_p > 0 else 0.0

    r2_label   = "sangat tinggi" if r2 >= 0.90 else "tinggi" if r2 >= 0.75 else "cukup" if r2 >= 0.50 else "rendah"
    rmse_label = "rendah" if rmse_rel < 5.0 else "moderat" if rmse_rel < 15.0 else "tinggi"

    st.markdown(
        f"""
<div class="report-highlight-box">
  <div class="report-highlight-title">Indikator Keberhasilan Proses</div>
  <ul>
    <li><b>Game</b>: {selected_game}</li>
    <li><b>Derajat Polinomial</b>: {poly_degree}</li>
    <li><b>R²</b>: {r2:.4f} (kecocokan {r2_label})</li>
    <li><b>RMSE</b>: {rmse_val:.4f} USD ({rmse_label})</li>
    <li><b>Titik Interpolasi</b>: {summary['n_missing']} ({summary['filled_pct']:.1f}% dari total observasi)</li>
  </ul>
</div>
""",
        unsafe_allow_html=True,
    )
