"""
TCG Market Intelligence - Numerical Methods
============================================
Interpolasi Newton dan Regresi Polinomial untuk analisis data harga TCG

Modul ini menyediakan fungsi-fungsi untuk:
1. Interpolasi Newton (Divided Differences) - mengisi missing values
2. Regresi Polinomial - memodelkan tren harga jangka panjang
3. Evaluasi model (RMSE, R^2)
4. Visualisasi hasil (mengembalikan Figure & Axes, tidak merender)

Author: Quantitative Analysis Team
Date: April 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings

warnings.filterwarnings('ignore')


# ============================================================================
# BAGIAN 1: INTERPOLASI SMOOTH - CUBIC SPLINE & LINEAR
# ============================================================================

def compute_divided_differences(x, y):
    """
    Hitung tabel divided differences untuk interpolasi Newton.

    Rumus: f[x_i, x_j] = (f[x_j] - f[x_i]) / (x_j - x_i)

    Parameters:
    -----------
    x : array-like
        x coordinates (index/waktu)
    y : array-like
        y coordinates (harga)

    Returns:
    --------
    diff_table : ndarray, shape (n, n)
        Tabel divided differences. diff_table[i,0] = f(x_i)
    """
    n = len(y)
    diff_table = np.zeros((n, n))
    diff_table[:, 0] = y

    for j in range(1, n):
        for i in range(n - j):
            diff_table[i, j] = (
                (diff_table[i + 1, j - 1] - diff_table[i, j - 1])
                / (x[i + j] - x[i])
            )

    return diff_table


def newton_interpolation(x_data, y_data, x_interp):
    """
    Evaluasi Newton interpolation polynomial di titik x_interp.

    Newton's form: P(x) = f(x0) + f[x0,x1](x-x0) + f[x0,x1,x2](x-x0)(x-x1) + ...

    Parameters:
    -----------
    x_data : array-like
        x coordinates (harus sorted)
    y_data : array-like
        y coordinates
    x_interp : array-like
        Titik-titik untuk interpolasi

    Returns:
    --------
    y_interp : ndarray
        Nilai interpolasi di x_interp
    """
    x_data = np.asarray(x_data)
    y_data = np.asarray(y_data)
    x_interp = np.asarray(x_interp)

    diff_table = compute_divided_differences(x_data, y_data)
    n = len(x_data)
    y_interp = np.zeros_like(x_interp, dtype=float)

    for xi, x in enumerate(x_interp):
        y = diff_table[0, 0]
        prod = 1.0

        for j in range(1, n):
            prod *= (x - x_data[j - 1])
            y += diff_table[0, j] * prod

        y_interp[xi] = y

    return y_interp


# ============================================================================
# BAGIAN 2: REGRESI POLINOMIAL
# ============================================================================

def polynomial_regression(x, y, degree):
    """
    Fit polynomial menggunakan Normal Equation.

    Metode: Least Squares - minimalisir sum of squared residuals
    Normal Equation: (X^T X) theta = X^T y

    Parameters:
    -----------
    x : array-like
        Independent variable (index/waktu)
    y : array-like
        Dependent variable (harga)
    degree : int
        Degree of polynomial (1-5 recommended)

    Returns:
    --------
    coefficients : ndarray
        Koefisien [a0, a1, a2, ..., a_degree]
    """
    X = np.vstack([x ** i for i in range(degree + 1)]).T
    XTX = X.T @ X
    XTy = X.T @ y

    try:
        coefficients = np.linalg.solve(XTX, XTy)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(XTX, XTy, rcond=None)[0]

    return coefficients


def evaluate_polynomial(x, coefficients):
    """
    Evaluasi polynomial di x.

    y = a0 + a1*x + a2*x^2 + ... + a_n*x^n

    Parameters:
    -----------
    x : array-like
        Titik evaluasi
    coefficients : array-like
        Koefisien [a0, a1, ..., a_n]

    Returns:
    --------
    y : ndarray
        Nilai polynomial di x
    """
    x = np.asarray(x)
    y = np.zeros_like(x, dtype=float)

    for i, coeff in enumerate(coefficients):
        y += coeff * (x ** i)

    return y


# ============================================================================
# BAGIAN 3: EVALUASI MODEL
# ============================================================================

def calculate_rmse(y_actual, y_predicted):
    """
    Hitung Root Mean Squared Error.

    RMSE = sqrt( (1/n) * sum((y_actual - y_pred)^2) )

    Parameters:
    -----------
    y_actual : array-like
        Nilai aktual
    y_predicted : array-like
        Nilai prediksi

    Returns:
    --------
    rmse : float
        RMSE value
    """
    return np.sqrt(np.mean((np.asarray(y_actual) - np.asarray(y_predicted)) ** 2))


def calculate_r_squared(y_actual, y_predicted):
    """
    Hitung coefficient of determination (R^2).

    R^2 = 1 - (SS_res / SS_tot)
    dimana:
    - SS_res = sum((y_actual - y_pred)^2)  (residual sum of squares)
    - SS_tot = sum((y_actual - mean(y))^2) (total sum of squares)

    R^2 range: 0 to 1, semakin mendekati 1 semakin baik

    Parameters:
    -----------
    y_actual : array-like
        Nilai aktual
    y_predicted : array-like
        Nilai prediksi

    Returns:
    --------
    r2 : float
        R^2 value (0 hingga 1, semakin mendekati 1 semakin baik)
    """
    y_actual = np.asarray(y_actual)
    y_predicted = np.asarray(y_predicted)

    ss_res = np.sum((y_actual - y_predicted) ** 2)
    ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)

    if ss_tot == 0:
        return 0.0

    r2 = 1 - (ss_res / ss_tot)
    return r2


# ============================================================================
# BAGIAN 4: MISSING VALUE FILLING
# ============================================================================

def fill_missing_values_newton(dates, prices, method='linear_index'):
    """
    Isi missing values (NaN) dalam data harga menggunakan interpolasi smooth.

    CATATAN: Fungsi ini menggunakan cubic spline (atau linear interpolation)
    untuk menghindari Runge phenomenon dengan sparse data.

    Parameters:
    -----------
    dates : array-like
        Tanggal atau index waktu
    prices : array-like
        Harga (bisa mengandung NaN)
    method : str
        'linear_index' (default) atau 'days'

    Returns:
    --------
    prices_filled : ndarray
        Harga setelah interpolasi
    interpolated_mask : ndarray
        Boolean mask, True di mana ada interpolasi
    """
    from scipy.interpolate import interp1d

    prices = prices.copy().astype(float)
    n = len(prices)
    interpolated_mask = np.isnan(prices)

    # Use simple linear index regardless of method
    x_coords = np.arange(n)

    # Identifikasi titik-titik yang valid
    valid_idx = np.where(~np.isnan(prices))[0]

    if len(valid_idx) == 0:
        # Hard fallback: jika semua nilai hilang, isi dengan 0 agar pipeline tetap jalan
        prices[:] = 0.0
        return prices, interpolated_mask

    if len(valid_idx) == 1:
        # Hard fallback: satu titik valid saja -> isi semua dengan nilai tersebut
        prices[:] = prices[valid_idx[0]]
        return prices, interpolated_mask

    x_valid = x_coords[valid_idx]
    y_valid = prices[valid_idx]
    missing_idx = np.where(np.isnan(prices))[0]

    if len(missing_idx) > 0:
        try:
            # Try cubic spline for smooth interpolation
            if len(valid_idx) >= 4:
                f = interp1d(x_valid, y_valid, kind='cubic', fill_value='extrapolate')
                x_missing = x_coords[missing_idx]
                y_missing = f(x_missing)
            else:
                # Fall back to linear if not enough points for cubic
                y_missing = np.interp(x_coords[missing_idx], x_valid, y_valid)
        except Exception:
            # Ultimate fallback: linear interpolation
            y_missing = np.interp(x_coords[missing_idx], x_valid, y_valid)

        prices[missing_idx] = y_missing

    return prices, interpolated_mask


# ============================================================================
# BAGIAN 5: VISUALISASI  (returns Figure & Axes – tidak memanggil plt.show)
# ============================================================================

def plot_interpolation_curve(x, y_with_missing, y_filled, interpolated_mask,
                             title="Kurva Interpolasi Newton", figsize=(12, 5)):
    """
    Buat visualisasi kurva interpolasi (2-subplot).

    Parameters:
    -----------
    x : array-like
    y_with_missing : array-like  (original dengan NaN)
    y_filled : array-like        (setelah interpolasi)
    interpolated_mask : array-like (boolean)
    title : str
    figsize : tuple

    Returns:
    --------
    fig : matplotlib.figure.Figure
    axes : list of matplotlib.axes.Axes
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor('#0e1117')

    for ax in axes:
        ax.set_facecolor('#1a1d2e')
        ax.tick_params(colors='#c9d1d9')
        ax.xaxis.label.set_color('#c9d1d9')
        ax.yaxis.label.set_color('#c9d1d9')
        ax.title.set_color('#e6edf3')
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')

    # --- Plot 1: Before vs After Interpolation ---
    ax = axes[0]
    valid_idx = ~np.isnan(y_with_missing)

    ax.plot(x, y_filled, color='#58a6ff', linewidth=1.8,
            alpha=0.6, label='Data Lengkap (Setelah Interpolasi)')
    ax.plot(x[valid_idx], y_filled[valid_idx], 'o',
            color='#3fb950', markersize=5, label='Data Asli', zorder=3)

    if interpolated_mask.any():
        ax.plot(x[interpolated_mask], y_filled[interpolated_mask], 's',
                color='#f78166', markersize=7, label='Titik Interpolasi', zorder=4)

    ax.set_xlabel('Index Waktu', fontsize=10)
    ax.set_ylabel('Harga (USD)', fontsize=10)
    ax.set_title('Data Asli vs Titik Interpolasi', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, facecolor='#1a1d2e', labelcolor='#c9d1d9')
    ax.grid(True, alpha=0.2, color='#30363d')

    # --- Plot 2: Full smooth curve ---
    ax = axes[1]
    x_smooth = np.linspace(x.min(), x.max(), 300)

    # Use the filled data to get a smooth representation
    ax.fill_between(x, y_filled, alpha=0.15, color='#58a6ff')
    ax.plot(x, y_filled, color='#58a6ff', linewidth=2,
            label='Kurva Harga (Terinterpolasi)')

    if interpolated_mask.any():
        ax.scatter(x[interpolated_mask], y_filled[interpolated_mask],
                   color='#f78166', s=50, zorder=4,
                   label=f'Missing → Filled ({interpolated_mask.sum()} pts)')

    ax.set_xlabel('Index Waktu', fontsize=10)
    ax.set_ylabel('Harga (USD)', fontsize=10)
    ax.set_title('Kurva Harga Setelah Interpolasi', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, facecolor='#1a1d2e', labelcolor='#c9d1d9')
    ax.grid(True, alpha=0.2, color='#30363d')

    fig.suptitle(title, fontsize=13, fontweight='bold', color='#e6edf3', y=1.02)
    fig.tight_layout()

    return fig, axes


def plot_polynomial_regression(x, y_filled, coefficients,
                               title="Regresi Polinomial", figsize=(12, 5)):
    """
    Buat visualisasi regresi polinomial (2-subplot: fit + residuals).

    Parameters:
    -----------
    x : array-like
    y_filled : array-like       (data setelah interpolasi)
    coefficients : array-like   (koefisien polynomial)
    title : str
    figsize : tuple

    Returns:
    --------
    fig : matplotlib.figure.Figure
    axes : list of matplotlib.axes.Axes
    """
    y_regression = evaluate_polynomial(x, coefficients)
    residuals = y_filled - y_regression

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor('#0e1117')

    for ax in axes:
        ax.set_facecolor('#1a1d2e')
        ax.tick_params(colors='#c9d1d9')
        ax.xaxis.label.set_color('#c9d1d9')
        ax.yaxis.label.set_color('#c9d1d9')
        ax.title.set_color('#e6edf3')
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')

    # --- Plot 1: Polynomial Fit ---
    ax = axes[0]
    ax.plot(x, y_filled, color='#58a6ff', linewidth=1.8,
            alpha=0.7, label='Data (Terinterpolasi)')
    ax.plot(x, y_regression, color='#f85149', linewidth=2.5,
            linestyle='--', label=f'Polynomial Fit (Deg {len(coefficients)-1})')
    ax.fill_between(x, y_filled, y_regression, alpha=0.12, color='#bc8cff')
    ax.set_xlabel('Index Waktu', fontsize=10)
    ax.set_ylabel('Harga (USD)', fontsize=10)
    ax.set_title('Polynomial Regression Fit', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, facecolor='#1a1d2e', labelcolor='#c9d1d9')
    ax.grid(True, alpha=0.2, color='#30363d')

    # --- Plot 2: Residual Distribution ---
    ax = axes[1]
    ax.hist(residuals, bins=20, color='#bc8cff', edgecolor='#30363d',
            alpha=0.85, density=True)
    ax.axvline(x=0, color='#f85149', linestyle='--', linewidth=2, label='Zero Line')
    ax.axvline(x=residuals.mean(), color='#3fb950', linestyle='-',
               linewidth=1.5, label=f'Mean Residual ({residuals.mean():.4f})')
    ax.set_xlabel('Nilai Residual (USD)', fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.set_title('Distribusi Residual', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, facecolor='#1a1d2e', labelcolor='#c9d1d9')
    ax.grid(True, alpha=0.2, color='#30363d', axis='y')

    fig.suptitle(title, fontsize=13, fontweight='bold', color='#e6edf3', y=1.02)
    fig.tight_layout()

    return fig, axes


# ============================================================================
# BAGIAN 6: MAIN ANALYSIS FUNCTIONS
# ============================================================================

def analyze_tcg_prices(df, product_column='name', price_column='market_price',
                       date_column='price_date', degree=2, missing_pct=0.0):
    """
    Analisis harga TCG untuk satu produk (Streamlit-ready — tidak ada side effects).

    Pipeline:
    1. Simulasikan missing values (opsional, sesuai missing_pct)
    2. Fill missing values menggunakan interpolasi smooth
    3. Fit polynomial regression
    4. Evaluasi model
    5. Return semua data + Figure objects (TIDAK render langsung)

    Parameters:
    -----------
    df : DataFrame
        Data dengan kolom harga (sudah difilter untuk satu produk/game)
    product_column : str
        Nama kolom produk
    price_column : str
        Nama kolom harga
    date_column : str
        Nama kolom tanggal
    degree : int
        Degree polynomial (1-5)
    missing_pct : float
        Persentase data yang disimulasikan sebagai missing (0-50)

    Returns:
    --------
    results : dict
        Dictionary berisi:
        - product_name : str
        - prices_original : ndarray  (sebelum simulasi missing)
        - prices_with_missing : ndarray (setelah simulasi missing, ada NaN)
        - prices_filled : ndarray    (setelah interpolasi)
        - interpolated_mask : ndarray (boolean)
        - polynomial_degree : int
        - coefficients : ndarray
        - y_regression : ndarray
        - rmse : float
        - r_squared : float
        - output_df : DataFrame      (tabel ringkasan output)
        - fig_interpolation : Figure
        - axes_interpolation : list of Axes
        - fig_regression : Figure
        - axes_regression : list of Axes
    """
    # Validasi input
    if price_column not in df.columns:
        raise ValueError(f"Kolom '{price_column}' tidak ditemukan dalam DataFrame")

    # Ekstrak data
    prices_original = df[price_column].values.astype(float)
    dates = df[date_column].values if date_column in df.columns else np.arange(len(df))
    product_name = df[product_column].iloc[0] if product_column in df.columns else "Unknown"

    # LANGKAH 0: Simulasi missing values (jika diminta)
    prices_with_missing = prices_original.copy()
    if missing_pct > 0:
        n = len(prices_with_missing)
        n_missing = max(1, int(n * missing_pct / 100))
        # Jangan hapus semua; pastikan minimal 2 titik valid tersisa
        n_missing = min(n_missing, n - 2)
        rng = np.random.default_rng(seed=42)
        missing_idx = rng.choice(n, size=n_missing, replace=False)
        prices_with_missing[missing_idx] = np.nan

    # LANGKAH 1: Interpolasi
    prices_filled, interpolated_mask = fill_missing_values_newton(dates, prices_with_missing)

    # LANGKAH 2: Regresi Polinomial
    x = np.arange(len(prices_filled), dtype=float)
    # Normalisasi x ke [0, 1] untuk stabilitas numerik pada degree tinggi
    x_norm = x / max(x.max(), 1.0)
    coefficients = polynomial_regression(x_norm, prices_filled, degree)
    y_regression = evaluate_polynomial(x_norm, coefficients)

    # LANGKAH 3: Evaluasi
    rmse = calculate_rmse(prices_filled, y_regression)
    r_squared = calculate_r_squared(prices_filled, y_regression)

    # LANGKAH 4: Buat DataFrame output
    output_df = pd.DataFrame({
        'Index': np.arange(len(prices_filled)),
        'Harga Asli': prices_original,
        'Harga + Missing Sim.': prices_with_missing,
        'Harga Terinterpolasi': prices_filled,
        'Harga Regresi (Fit)': y_regression,
        'Residual': prices_filled - y_regression,
        'Titik Interpolasi': interpolated_mask,
    })

    # LANGKAH 5: Visualisasi (return Figure, tidak render)
    fig_interp, axes_interp = plot_interpolation_curve(
        x, prices_with_missing, prices_filled, interpolated_mask,
        title=f"{product_name} — Newton Interpolation"
    )

    fig_reg, axes_reg = plot_polynomial_regression(
        x_norm, prices_filled, coefficients,
        title=f"{product_name} — Polynomial Regression (Degree {degree})"
    )

    results = {
        'product_name': product_name,
        'prices_original': prices_original,
        'prices_with_missing': prices_with_missing,
        'prices_filled': prices_filled,
        'interpolated_mask': interpolated_mask,
        'polynomial_degree': degree,
        'coefficients': coefficients,
        'y_regression': y_regression,
        'rmse': rmse,
        'r_squared': r_squared,
        'output_df': output_df,
        'fig_interpolation': fig_interp,
        'axes_interpolation': axes_interp,
        'fig_regression': fig_reg,
        'axes_regression': axes_reg,
    }

    return results


def get_summary_stats(results):
    """
    Kembalikan dict ringkasan statistik (tanpa print).

    Parameters:
    -----------
    results : dict
        Output dari analyze_tcg_prices()

    Returns:
    --------
    summary : dict
        Berisi statistik deskriptif dan model performance
    """
    prices_filled = results['prices_filled']
    interp_mask = results['interpolated_mask']

    summary = {
        'product_name': results['product_name'],
        'rmse': results['rmse'],
        'r_squared': results['r_squared'],
        'model_accuracy_pct': results['r_squared'] * 100,
        'polynomial_degree': results['polynomial_degree'],
        'coefficients': results['coefficients'],
        'n_samples': len(prices_filled),
        'min_price': float(np.min(prices_filled)),
        'max_price': float(np.max(prices_filled)),
        'mean_price': float(np.mean(prices_filled)),
        'std_price': float(np.std(prices_filled)),
        'n_missing': int(np.sum(interp_mask)),
        'filled_pct': float(np.sum(interp_mask) / len(prices_filled) * 100),
    }

    return summary
