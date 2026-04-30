"""
TCG Market Intelligence - Numerical Methods
============================================
Interpolasi Newton dan Regresi Polinomial untuk analisis data harga TCG

Modul ini menyediakan fungsi-fungsi untuk:
1. Interpolasi Newton (Divided Differences) - mengisi missing values
2. Regresi Polinomial - memodelkan tren harga jangka panjang
3. Evaluasi model (RMSE, R^2)
4. Visualisasi hasil

Author: Quantitative Analysis Team
Date: April 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
            diff_table[i, j] = (diff_table[i+1, j-1] - diff_table[i, j-1]) / (x[i+j] - x[i])
    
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
            prod *= (x - x_data[j-1])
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
    X = np.vstack([x**i for i in range(degree+1)]).T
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
    return np.sqrt(np.mean((np.asarray(y_actual) - np.asarray(y_predicted))**2))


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
    
    ss_res = np.sum((y_actual - y_predicted)**2)
    ss_tot = np.sum((y_actual - np.mean(y_actual))**2)
    
    if ss_tot == 0:
        return 0
    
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
    
    if method == 'linear_index':
        x_coords = np.arange(n)
    else:
        x_coords = np.arange(n)
    
    # Identifikasi titik-titik yang valid
    valid_idx = np.where(~np.isnan(prices))[0]
    
    if len(valid_idx) == 0:
        # Hard fallback: jika semua nilai hilang, isi dengan 0 agar pipeline tetap jalan
        print("Warning: Semua nilai NaN, fallback isi 0.0")
        prices[:] = 0.0
        return prices, interpolated_mask
    if len(valid_idx) == 1:
        # Hard fallback: satu titik valid saja -> isi semua dengan nilai tersebut
        print("Warning: Hanya 1 titik valid, fallback constant fill")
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
        except:
            # Ultimate fallback: linear interpolation
            y_missing = np.interp(x_coords[missing_idx], x_valid, y_valid)
        
        prices[missing_idx] = y_missing
    
    return prices, interpolated_mask


# ============================================================================
# BAGIAN 5: VISUALISASI
# ============================================================================

def plot_results(x, y_with_missing, y_filled, interpolated_mask, 
                 coefficients, title="Analysis Results", figsize=(16, 10)):
    """
    Buat 4-subplot visualization.
    
    Parameters:
    -----------
    x : array-like
        x coordinates
    y_with_missing : array-like
        Original y dengan NaN
    y_filled : array-like
        Y setelah interpolasi
    interpolated_mask : array-like
        Boolean mask dari interpolasi
    coefficients : array-like
        Koefisien polynomial
    title : str
        Judul figure
    figsize : tuple
        Ukuran figure
    
    Returns:
    --------
    fig, axes : matplotlib objects
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Plot 1: Original + Interpolation
    ax = axes[0, 0]
    valid_idx = ~np.isnan(y_with_missing)
    ax.plot(x[valid_idx], y_filled[valid_idx], 'bo-', label='Original', markersize=6, linewidth=2)
    ax.plot(x[interpolated_mask], y_filled[interpolated_mask], 'rs', label='Interpolated', markersize=8)
    ax.set_xlabel('Index', fontsize=11)
    ax.set_ylabel('Price (USD)', fontsize=11)
    ax.set_title('Data + Interpolation', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Polynomial Regression
    ax = axes[0, 1]
    y_regression = evaluate_polynomial(x, coefficients)
    ax.plot(x, y_filled, 'b-', label='Data', linewidth=2, alpha=0.6)
    ax.plot(x, y_regression, 'r-', label='Polynomial Fit', linewidth=2.5)
    ax.fill_between(x, y_filled, y_regression, alpha=0.2)
    ax.set_xlabel('Index', fontsize=11)
    ax.set_ylabel('Price (USD)', fontsize=11)
    ax.set_title('Polynomial Regression', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Residuals
    ax = axes[1, 0]
    residuals = y_filled - y_regression
    ax.plot(x, residuals, 'go-', linewidth=2, markersize=6)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax.fill_between(x, 0, residuals, alpha=0.3)
    ax.set_xlabel('Index', fontsize=11)
    ax.set_ylabel('Residual (USD)', fontsize=11)
    ax.set_title('Residuals', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Residual Distribution
    ax = axes[1, 1]
    ax.hist(residuals, bins=15, edgecolor='black', alpha=0.7, color='skyblue')
    ax.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero')
    ax.set_xlabel('Residual Value (USD)', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title('Residual Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    return fig, axes


def print_summary_statistics(results):
    """
    Print summary statistics dari hasil analisis.
    
    Parameters:
    -----------
    results : dict
        Output dari analyze_tcg_prices()
    """
    print("\n" + "="*70)
    print(f"SUMMARY STATISTICS: {results['product_name']}")
    print("="*70)
    
    print(f"\nModel Performance:")
    print(f"   RMSE:                    {results['rmse']:.8f} USD")
    print(f"   R^2:                     {results['r_squared']:.8f}")
    print(f"   Model Accuracy:          {results['r_squared']*100:.2f}%")
    
    print(f"\nPolynomial Regression (Degree {results['polynomial_degree']}):")
    for i, coeff in enumerate(results['coefficients']):
        if i == 0:
            print(f"   a0 (intercept):          {coeff:.8f}")
        elif i == 1:
            print(f"   a1 (linear):             {coeff:.8f}")
        else:
            print(f"   a{i} (degree {i}):             {coeff:.8f}")
    
    prices_filled = results['prices_filled']
    print(f"\nData Statistics:")
    print(f"   Sample Size:             {len(prices_filled)}")
    print(f"   Min Price:               ${np.min(prices_filled):.2f}")
    print(f"   Max Price:               ${np.max(prices_filled):.2f}")
    print(f"   Mean Price:              ${np.mean(prices_filled):.2f}")
    print(f"   Std Deviation:           ${np.std(prices_filled):.2f}")
    
    interp_mask = results['interpolated_mask']
    print(f"\nInterpolation Statistics:")
    print(f"   Missing Values Found:    {np.sum(interp_mask)}")
    print(f"   Filled Percentage:       {np.sum(interp_mask)/len(prices_filled)*100:.2f}%")
    print(f"   Total Data Points:       {len(prices_filled)}")
    
    print("\n" + "="*70 + "\n")


# ============================================================================
# BAGIAN 6: MAIN ANALYSIS FUNCTIONS
# ============================================================================

def analyze_tcg_prices(df, product_column='name', price_column='market_price',
                      date_column='price_date', degree=2, plot=True):
    """
    Analisis harga TCG untuk satu produk.
    
    Pipeline:
    1. Fill missing values menggunakan interpolasi
    2. Fit polynomial regression
    3. Evaluasi model
    4. Visualisasi hasil
    
    Parameters:
    -----------
    df : DataFrame
        Data dengan kolom harga
    product_column : str
        Nama kolom produk
    price_column : str
        Nama kolom harga
    date_column : str
        Nama kolom tanggal
    degree : int
        Degree polynomial (2-5)
    plot : bool
        Jika True, generate visualisasi
    
    Returns:
    --------
    results : dict
        Dictionary berisi:
        - prices_filled: harga setelah interpolasi
        - interpolated_mask: boolean mask
        - coefficients: koefisien regresi
        - y_regression: nilai regresi
        - rmse: RMSE value
        - r_squared: R^2 value
        - fig, axes: matplotlib objects (jika plot=True)
    """
    # Validasi input
    if price_column not in df.columns:
        raise ValueError(f"Kolom '{price_column}' tidak ditemukan")
    
    # Ekstrak data
    prices = df[price_column].values.astype(float)
    dates = df[date_column].values if date_column in df.columns else np.arange(len(df))
    product_name = df[product_column].iloc[0] if product_column in df.columns else "Unknown"
    
    # LANGKAH 1: Interpolasi
    prices_filled, interpolated_mask = fill_missing_values_newton(dates, prices)
    
    # LANGKAH 2: Regresi Polinomial
    x = np.arange(len(prices_filled))
    coefficients = polynomial_regression(x, prices_filled, degree)
    y_regression = evaluate_polynomial(x, coefficients)
    
    # LANGKAH 3: Evaluasi
    rmse = calculate_rmse(prices_filled, y_regression)
    r_squared = calculate_r_squared(prices_filled, y_regression)
    
    # LANGKAH 4: Visualisasi (optional)
    fig, axes = None, None
    if plot:
        fig, axes = plot_results(
            x, prices, prices_filled, interpolated_mask, coefficients,
            title=f"{product_name} - Newton Interpolation + Degree-{degree} Polynomial"
        )
    
    results = {
        'product_name': product_name,
        'prices_filled': prices_filled,
        'interpolated_mask': interpolated_mask,
        'polynomial_degree': degree,
        'coefficients': coefficients,
        'y_regression': y_regression,
        'rmse': rmse,
        'r_squared': r_squared,
        'fig': fig,
        'axes': axes
    }
    
    return results


def batch_analyze_tcg(df, game_column='game', product_column='name', 
                      price_column='market_price', degree=2, max_products=None):
    """
    Batch analysis untuk multiple games/products.
    
    Parameters:
    -----------
    df : DataFrame
        Data TCG lengkap
    game_column : str
        Kolom game
    product_column : str
        Kolom produk
    price_column : str
        Kolom harga
    degree : int
        Degree polynomial
    max_products : int
        Max produk per game
    
    Returns:
    --------
    results : dict
        Dictionary berisi hasil untuk setiap game
    """
    results = {}
    
    for game in df[game_column].unique():
        game_df = df[df[game_column] == game]
        
        if max_products:
            game_df = game_df.head(max_products)
        
        try:
            game_results = analyze_tcg_prices(
                game_df, product_column, price_column,
                degree=degree, plot=False
            )
            results[game] = game_results
        except Exception as e:
            print(f"Error analyzing {game}: {str(e)}")
    
    return results
