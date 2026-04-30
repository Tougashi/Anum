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

    with st.expander("Lihat Preview Data", expanded=False):
        t1, t2 = st.columns(2)

        safe_market_cols = [c for c in MARKET_DISPLAY_COLS if c in df_market.columns]
        with t1:
            st.markdown("**Market Data** (8 baris pertama)")
            st.dataframe(df_market[safe_market_cols].head(8),
                         use_container_width=True, hide_index=True)

        safe_vol_cols = [c for c in VOLATILITY_DISPLAY_COLS if c in df_volatility.columns]
        with t2:
            st.markdown("**Volatility Data** (8 baris pertama)")
            st.dataframe(df_volatility[safe_vol_cols].head(8),
                         use_container_width=True, hide_index=True)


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
    st.dataframe(
        display_stats.style.format({
            "Median Drift":       "{:.4f}",
            "Median Volatility":  "{:.4f}",
            "Median Sharpe":      "{:.4f}",
            "Mean Drift":         "{:.4f}",
            "Mean Volatility":    "{:.4f}",
            "Mean Sharpe":        "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
        height=250,
    )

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

    with st.expander("Tabel Kualitas Data per Game"):
        quality_df = per_game_quality_summary(df_market, "market_price")
        st.dataframe(quality_df, use_container_width=True, hide_index=True)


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
    st.dataframe(
        df_filtered[safe_cols].sort_values("market_price", ascending=False, na_position="last"),
        use_container_width=True,
        hide_index=True,
        height=400,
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
            st.dataframe(
                merged.sort_values("sharpe_ratio", ascending=False, na_position="last"),
                use_container_width=True,
                hide_index=True,
                height=300,
            )

    csv = df_filtered.to_csv(index=False).encode("utf-8")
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

    with st.expander("Lihat Log Data Numerik"):
        raw_cols = [
            c for c in [
                "product_id", "name", "game", "rarity",
                "market_price", "low_price", "mid_price", "high_price", "price_date",
            ]
            if c in results["source_df"].columns
        ]
        st.markdown("**Data mentah terfilter**")
        st.dataframe(results["source_df"][raw_cols].head(20),
                     use_container_width=True, hide_index=True)

        st.markdown("**Data terkomputasi**")
        out = results["output_df"].copy()
        out["Titik Interpolasi"] = out["Titik Interpolasi"].map({True: "Ya", False: "Tidak"})
        st.dataframe(
            out.style.format({
                "Harga Asli":             "{:.4f}",
                "Harga + Missing Sim.":   "{:.4f}",
                "Harga Terinterpolasi":   "{:.4f}",
                "Harga Regresi (Fit)":    "{:.4f}",
                "Residual":               "{:.4f}",
            }),
            use_container_width=True,
            height=360,
        )

        csv = results["output_df"].to_csv(index=False).encode("utf-8")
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

    st.info(
        f"Model regresi polinomial derajat {poly_degree} pada data {selected_game} menghasilkan "
        f"R² sebesar {r2:.4f} (kecocokan {r2_label}) dan RMSE {rmse_val:.4f} USD ({rmse_label}). "
        f"Interpolasi Newton mengisi {summary['n_missing']} titik "
        f"({summary['filled_pct']:.1f}% dari total observasi).",
        icon=":material/insights:",
    )
