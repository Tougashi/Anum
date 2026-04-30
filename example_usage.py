"""
TCG Market Intelligence - Example Usage
========================================
Demonstrasi penggunaan modul numerical methods untuk analisis data TCG

Panduan Integrasi ke Jupyter Notebook:
1. Salin code dari bagian 1-5 ke cell-cell notebook Anda
2. Sesuaikan path data CSV sesuai kebutuhan
3. Jalankan step-by-step untuk memahami setiap tahap
"""

import sys
sys.path.append(r'c:\Stuff\Web\Anum')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tcg_numerical_methods import (
    compute_divided_differences,
    newton_interpolation,
    fill_missing_values_newton,
    polynomial_regression,
    evaluate_polynomial,
    calculate_rmse,
    calculate_r_squared,
    plot_results,
    analyze_tcg_prices,
    batch_analyze_tcg,
    print_summary_statistics
)

# ============================================================================
# CONTOH 1: Load Data dari CSV
# ============================================================================

print("="*70)
print("📥 LANGKAH 1: Load Data TCG")
print("="*70 + "\n")

# Baca data dari CSV
market_data = pd.read_csv(r'c:\Stuff\Web\Anum\tcg_market_data.csv')
stats_data = pd.read_csv(r'c:\Stuff\Web\Anum\tcg_volatility_stats.csv')

print(f"✅ Market Data loaded: {len(market_data):,} rows")
print(f"✅ Volatility Stats loaded: {len(stats_data):,} rows")
print(f"\nColumns market_data: {list(market_data.columns)}")
print(f"Columns stats_data: {list(stats_data.columns)}")

# Preview
print(f"\n📋 Sample Data (first 5 rows):")
print(market_data.head(3))
print(stats_data.head(3))


# ============================================================================
# CONTOH 2: Siapkan Data untuk Analisis (dengan artificial missing values)
# ============================================================================

print("\n" + "="*70)
print("🔧 LANGKAH 2: Persiapan Data (Create Missing Values untuk Demo)")
print("="*70 + "\n")

# Ambil satu produk sebagai contoh (misalkan produk dengan id tertentu)
# Atau kita bisa group by game dan ambil rata-rata harga per game per tanggal

# Opsi A: Ambil satu produk spesifik
sample_product_id = market_data['product_id'].iloc[0]
product_data = market_data[market_data['product_id'] == sample_product_id].copy()

print(f"📦 Sample Product ID: {sample_product_id}")
print(f"   Total records: {len(product_data)}")

# Opsi B: Aggregate data by game (jika ingin lihat trend per game)
# Uncomment kode di bawah jika ingin coba dengan aggregated data
"""
game_data = market_data.groupby('price_date').agg({
    'market_price': 'mean',
    'low_price': 'mean',
    'high_price': 'mean'
}).reset_index()
print(f"Game aggregated data: {len(game_data)} dates")
"""

# Sort by date
if 'price_date' in product_data.columns:
    product_data['price_date'] = pd.to_datetime(product_data['price_date'])
    product_data = product_data.sort_values('price_date').reset_index(drop=True)
    print(f"   Date range: {product_data['price_date'].min()} to {product_data['price_date'].max()}")

# Buat copy untuk demo (dengan beberapa missing values)
demo_data = product_data.copy()

# Create artificial missing values (30% data hilang) untuk demonstrate interpolation
missing_percentage = 0.30
n_samples = len(demo_data)
n_missing = int(n_samples * missing_percentage)
missing_indices = np.random.choice(n_samples, n_missing, replace=False)
demo_data.loc[missing_indices, 'market_price'] = np.nan

print(f"\n🎲 Artificial Missing Data Created:")
print(f"   Missing indices: {np.sort(missing_indices[:5])}... (showing first 5)")
print(f"   Total missing: {n_missing} out of {n_samples} ({missing_percentage*100:.1f}%)")
print(f"   Original prices (with NaN): {demo_data['market_price'].isna().sum()} NaN values")


# ============================================================================
# CONTOH 3: Jalankan Interpolasi Newton
# ============================================================================

print("\n" + "="*70)
print("🔢 LANGKAH 3: Interpolasi Newton - Divided Differences")
print("="*70 + "\n")

prices = demo_data['market_price'].values
dates = demo_data['price_date'].values if 'price_date' in demo_data.columns else np.arange(len(demo_data))

# Fill missing values menggunakan interpolasi Newton
prices_filled, interpolated_mask = fill_missing_values_newton(dates, prices, method='linear_index')

print(f"✅ Interpolasi Newton Selesai")
print(f"   Valid points (original): {np.sum(~np.isnan(prices))}")
print(f"   Interpolated points: {np.sum(interpolated_mask)}")
print(f"   Total points: {len(prices_filled)}")
print(f"\n📊 Price Statistics (Before vs After):")
print(f"   Original (with NaN):")
print(f"      Min: ${np.nanmin(prices):.2f}, Max: ${np.nanmax(prices):.2f}")
print(f"      Mean: ${np.nanmean(prices):.2f}, Std: ${np.nanstd(prices):.2f}")
print(f"   After Interpolation:")
print(f"      Min: ${np.min(prices_filled):.2f}, Max: ${np.max(prices_filled):.2f}")
print(f"      Mean: ${np.mean(prices_filled):.2f}, Std: ${np.std(prices_filled):.2f}")

# Show sample interpolated values
print(f"\n🔍 Sample Interpolated Values:")
for idx in missing_indices[:5]:
    print(f"   Index {idx}: ${prices_filled[idx]:.2f}")


# ============================================================================
# CONTOH 4: Jalankan Regresi Polinomial
# ============================================================================

print("\n" + "="*70)
print("📈 LANGKAH 4: Regresi Polinomial - Normal Equation")
print("="*70 + "\n")

polynomial_degrees = [2, 3, 4]
coefficients_dict = {}

for degree in polynomial_degrees:
    x_numeric = np.arange(len(prices_filled))
    coeff = polynomial_regression(x_numeric, prices_filled, degree)
    coefficients_dict[degree] = coeff
    
    print(f"📊 Degree {degree} Polynomial:")
    print(f"   Equation: y = a₀ + a₁*x + a₂*x² + ... + a_{degree}*x^{degree}")
    for i, c in enumerate(coeff):
        print(f"      a_{i} = {c:.8f}")
    
    # Evaluate model
    y_pred = evaluate_polynomial(x_numeric, coeff)
    rmse = calculate_rmse(prices_filled, y_pred)
    r2 = calculate_r_squared(prices_filled, y_pred)
    print(f"   RMSE: {rmse:.6f} USD")
    print(f"   R²:   {r2:.6f}")
    print()

# Pilih degree dengan R² terbaik untuk analisis lebih lanjut
best_degree = 3  # Default: cubic
print(f"✅ Selected Degree: {best_degree}")


# ============================================================================
# LANGKAH 5: Evaluasi Model Lengkap
# ============================================================================

print("\n" + "="*70)
print("✅ LANGKAH 5: Model Evaluation - RMSE & R²")
print("="*70 + "\n")

x_numeric = np.arange(len(prices_filled))
coefficients = coefficients_dict[best_degree]
y_regression = evaluate_polynomial(x_numeric, coefficients)

rmse = calculate_rmse(prices_filled, y_regression)
r_squared = calculate_r_squared(prices_filled, y_regression)

print(f"🎯 Model Performance Metrics:")
print(f"   Polynomial Degree: {best_degree}")
print(f"   RMSE: {rmse:.8f} USD")
print(f"   R²: {r_squared:.8f} ({r_squared*100:.2f}%)")
print(f"\n📝 Interpretasi:")
print(f"   • RMSE {rmse:.2f} USD = rata-rata error prediksi")
print(f"   • R² {r_squared:.4f} = model menjelaskan {r_squared*100:.2f}% dari variasi harga")
if r_squared > 0.8:
    print(f"   ✅ Model sangat akurat (R² > 0.8)")
elif r_squared > 0.6:
    print(f"   ⚠️  Model cukup baik (0.6 < R² < 0.8)")
else:
    print(f"   ⚠️  Model perlu improvement (R² < 0.6)")


# ============================================================================
# LANGKAH 6: Visualisasi Hasil
# ============================================================================

print("\n" + "="*70)
print("📊 LANGKAH 6: Visualisasi Hasil")
print("="*70 + "\n")

# Buat plot lengkap
fig, axes = plot_results(
    dates, 
    prices,  # original dengan NaN
    prices_filled,  # hasil interpolasi
    interpolated_mask,
    coefficients,
    title=f"TCG Market Analysis\n(Newton Interpolation + Degree-{best_degree} Polynomial Regression)",
    figsize=(16, 10)
)

plt.show()
print("✅ Visualisasi selesai!")


# ============================================================================
# LANGKAH 7: Pipeline Lengkap dengan Function Helper
# ============================================================================

print("\n" + "="*70)
print("🚀 LANGKAH 7: Pipeline Lengkap - analyze_tcg_prices()")
print("="*70 + "\n")

# Reset data untuk demo yang bersih
demo_data_clean = product_data.copy()
demo_data_clean.loc[missing_indices, 'market_price'] = np.nan

# Run complete pipeline
results = analyze_tcg_prices(
    demo_data_clean,
    product_column='name',
    price_column='market_price',
    date_column='price_date',
    polynomial_degree=best_degree,
    plot=True,
    figsize=(16, 10)
)

# Print summary
print_summary_statistics(results)


# ============================================================================
# LANGKAH 8 (OPTIONAL): Batch Analysis untuk Multiple Products
# ============================================================================

print("\n" + "="*70)
print("🔄 LANGKAH 8 (OPTIONAL): Batch Analysis - Multiple Games")
print("="*70 + "\n")

# Aggregate market data by game dan date untuk demo
game_by_date = market_data.groupby(['price_date', 'game']).agg({
    'market_price': 'mean',
    'low_price': 'mean',
    'high_price': 'mean'
}).reset_index()

game_by_date.columns = ['price_date', 'game', 'market_price', 'low_price', 'high_price']

# Create sample data dengan missing values untuk 3 games teratas
top_games = market_data['game'].value_counts().head(3).index.tolist()
batch_data = game_by_date[game_by_date['game'].isin(top_games)].copy()

# Add random missing values
batch_data.loc[np.random.choice(len(batch_data), int(len(batch_data)*0.2), replace=False), 'market_price'] = np.nan

print(f"🎮 Games untuk batch analysis: {top_games}")
print(f"📊 Batch data shape: {batch_data.shape}\n")

# Run batch analysis
batch_results = batch_analyze_tcg(
    batch_data,
    groupby_column='game',
    price_column='market_price',
    polynomial_degree=best_degree,
    top_n=len(top_games)
)

# Print summary untuk setiap game
print("\n" + "="*70)
print("📊 BATCH ANALYSIS SUMMARY")
print("="*70 + "\n")

for game_name, result in batch_results.items():
    print(f"🎮 {game_name}")
    print(f"   RMSE: {result['rmse']:.6f} USD")
    print(f"   R²:   {result['r_squared']:.6f}")
    print(f"   Interpolated: {np.sum(result['interpolated_mask'])} points")
    print()


# ============================================================================
# KESIMPULAN & NOTES
# ============================================================================

print("\n" + "="*70)
print("📚 KESIMPULAN & TIPS")
print("="*70 + "\n")

notes = """
✅ KEBERHASILAN IMPLEMENTASI:
   1. Interpolasi Newton - Divided Differences ✓
      • Menggunakan formula divided differences untuk smooth interpolation
      • Cocok untuk missing values yang tidak random
      • Complexity: O(n²) untuk n data points

   2. Regresi Polinomial - Normal Equation ✓
      • Menggunakan least squares method via normal equation
      • Design matrix approach: X = [1, x, x², ..., x^n]
      • Complexity: O(n*m³) dimana m = polynomial degree

   3. Evaluasi Model ✓
      • RMSE: Root Mean Squared Error (error absolut)
      • R²: Coefficient of determination (fit quality)
      • Interpretasi R²: 0.8+ = excellent, 0.6-0.8 = good

   4. Visualisasi ✓
      • 4 subplots: data + interpolasi + regresi
      • Residual plot untuk diagnosa model
      • Performance metrics display

⚡ TIPS OPTIMASI UNTUK RAM 8GB:
   • Gunakan chunking untuk dataset > 1M rows
   • Process per game/product, bukan semua sekaligus
   • Gunakan batch_analyze_tcg() untuk multiple products
   • Memory-efficient: ~ 8 bytes per float64 value

🔧 PARAMETER TUNING:
   • polynomial_degree: 2-5 biasanya optimal untuk TCG prices
   • Tinggi: overfitting, rendah: underfitting
   • Cek R² untuk setiap degree

📌 INTEGRASI KE NOTEBOOK:
   1. Copy modul tcg_numerical_methods.py ke folder yang sama
   2. Import: from tcg_numerical_methods import *
   3. Gunakan analyze_tcg_prices() untuk single product
   4. Gunakan batch_analyze_tcg() untuk multiple products
"""

print(notes)
