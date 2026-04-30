"""
app.py — Komposisi halaman utama TCG Market Analytics Dashboard (v2).

Arsitektur enterprise:
  - data.py       → akses data, caching, filter, quality metrics
  - analysis.py   → kalkulasi & plotting (no side-effects)
  - components.py → komponen UI Streamlit yang reusable
  - styles.py     → injeksi CSS dark-theme
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import streamlit as st

# Ensure repo root is importable in cloud/local execution contexts.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard_ui.components import (
    render_dataset_overview,
    render_game_comparison,
    render_data_quality,
    render_numerical_analysis,
    render_product_explorer,
    render_sidebar,
)
from dashboard_ui.data import (
    filter_market,
    load_market,
    load_volatility,
)
from dashboard_ui.styles import inject_styles
from tcg_numerical_methods import analyze_tcg_prices, get_summary_stats


# ---------------------------------------------------------------------------
# Halaman utama
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="TCG Market Analytics",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    # Persist hasil komputasi agar tidak hilang saat rerun (mis. pagination Prev/Next)
    if "analysis_ready" not in st.session_state:
        st.session_state["analysis_ready"] = False
    if "analysis_results" not in st.session_state:
        st.session_state["analysis_results"] = None
    if "analysis_summary" not in st.session_state:
        st.session_state["analysis_summary"] = None
    if "analysis_selected_game" not in st.session_state:
        st.session_state["analysis_selected_game"] = None
    if "analysis_poly_degree" not in st.session_state:
        st.session_state["analysis_poly_degree"] = None

    # ── Muat data ──────────────────────────────────────────────────────────
    try:
        df_market     = load_market()
        df_volatility = load_volatility()
    except Exception as exc:
        st.error(f"Data tidak dapat dimuat: {exc}")
        st.stop()

    # ── Sidebar ────────────────────────────────────────────────────────────
    (
        selected_game,
        selected_rarity,
        search_query,
        poly_degree,
        missing_pct,
        run_analysis,
    ) = render_sidebar(df_market)

    # ── Header ─────────────────────────────────────────────────────────────
    st.title(":material/monitoring: TCG Market Analytics")
    st.caption(
        "Dashboard analitik data harga kartu TCG interpolasi Newton, regresi polinomial, "
        "komparasi antar game, dan visualisasi kualitas data."
    )

    # ── Tab navigasi ───────────────────────────────────────────────────────
    tab_overview, tab_comparison, tab_quality, tab_explorer, tab_analysis = st.tabs([
        ":material/dashboard: Overview",
        ":material/compare: Perbandingan Game",
        ":material/health_metrics: Kualitas Data",
        ":material/search: Eksplorasi Produk",
        ":material/analytics: Analisis Numerik",
    ])

    # ── Tab 1: Overview ────────────────────────────────────────────────────
    with tab_overview:
        render_dataset_overview(df_market, df_volatility)

    # ── Tab 2: Perbandingan Game ───────────────────────────────────────────
    with tab_comparison:
        render_game_comparison(df_volatility)

    # ── Tab 3: Kualitas Data ───────────────────────────────────────────────
    with tab_quality:
        render_data_quality(df_market, selected_game)

    # ── Tab 4: Eksplorasi Produk ───────────────────────────────────────────
    with tab_explorer:
        render_product_explorer(
            df_market,
            df_volatility,
            selected_game,
            selected_rarity,
            search_query,
        )

    # ── Tab 5: Analisis Numerik ────────────────────────────────────────────
    with tab_analysis:
        st.subheader(":material/analytics: Analisis Numerik")
        st.caption(
            f"Game terpilih: **{selected_game}** · "
            f"Derajat polinomial: **{poly_degree}** · "
            f"Simulasi missing: **{missing_pct}%**"
        )

        if run_analysis:
            df_game = filter_market(df_market, selected_game)

            if df_game.empty:
                st.error(f"Data untuk game **{selected_game}** tidak tersedia.")
                st.stop()

            if len(df_game) < 3:
                st.warning(
                    f"Jumlah baris data untuk **{selected_game}** terlalu sedikit "
                    "untuk analisis numerik (minimum 3)."
                )
                st.stop()

            with st.spinner("Menjalankan komputasi numerik …"):
                try:
                    results = analyze_tcg_prices(
                        df=df_game,
                        product_column="game",
                        price_column="market_price",
                        date_column="price_date",
                        degree=poly_degree,
                        missing_pct=missing_pct,
                    )
                    summary = get_summary_stats(results)
                    results["source_df"] = df_game

                    st.session_state["analysis_results"] = results
                    st.session_state["analysis_summary"] = summary
                    st.session_state["analysis_selected_game"] = selected_game
                    st.session_state["analysis_poly_degree"] = poly_degree
                    st.session_state["analysis_ready"] = True
                except Exception as exc:
                    st.error(f"Komputasi tidak dapat diselesaikan: {exc}")
                    st.stop()

        if not st.session_state["analysis_ready"]:
            st.info(
                "Pilih parameter di panel samping, lalu tekan **Jalankan Komputasi** "
                "untuk menampilkan interpolasi Newton dan regresi polinomial.",
                icon=":material/insights:",
            )
            return

        if (
            st.session_state["analysis_selected_game"] != selected_game
            or st.session_state["analysis_poly_degree"] != poly_degree
        ):
            st.warning(
                "Parameter saat ini berbeda dengan hasil yang ditampilkan. "
                "Tekan **Jalankan Komputasi** untuk memperbarui hasil."
            )

        render_numerical_analysis(
            st.session_state["analysis_results"],
            st.session_state["analysis_summary"],
            st.session_state["analysis_selected_game"] or selected_game,
            st.session_state["analysis_poly_degree"] or poly_degree,
        )


if __name__ == "__main__":
    main()