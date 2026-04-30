   # BAB IV: HASIL DAN PEMBAHASAN

   ## 4.1 Penyajian Hasil Implementasi

   Penelitian ini mengimplementasikan metode numerik untuk analisis harga kartu TCG berbasis data Kaggle. Alur utama meliputi: (1) praproses data dan penanganan nilai hilang, (2) interpolasi Newton untuk mengisi data kosong, (3) regresi polinomial untuk pemodelan tren, dan (4) evaluasi performa model menggunakan RMSE dan koefisien determinasi ($R^2$).

   ### 4.1.1 Tabel Komputasi

   Tabel berikut menampilkan hasil komputasi utama berupa perbandingan antara harga asli (setelah data valid dipilih dari Kaggle) dan harga hasil interpolasi Newton.

   > **Petunjuk screenshot yang perlu disisipkan:**
   > - Ambil screenshot output tabel DataFrame dari notebook yang berisi kolom:
   >   - Hari ke-n / Index
   >   - Harga Asli
   >   - Harga Hasil Interpolasi Newton
   > - Letakkan screenshot tepat di bawah subbab ini.

   **Contoh format tabel (isi dengan hasil aktual dari notebook):**

   | Hari ke-n | Harga Asli (USD) | Harga Hasil Interpolasi Newton (USD) |
   |---|---:|---:|
   | 1 | ... | ... |
   | 2 | ... | ... |
   | 3 | ... | ... |
   | ... | ... | ... |
   | n | ... | ... |

   **[SISIPKAN SCREENSHOT 1 DI SINI: Tabel Komputasi Hari ke-n, Harga Asli, Harga Interpolasi]**

   ---

   ### 4.1.2 Visualisasi Grafik

   Hasil visualisasi menunjukkan hubungan antara data harga asli, titik hasil interpolasi, serta kurva regresi polinomial. Grafik ini digunakan untuk melihat apakah model mampu menangkap pola tren harga pasar.

   > **Petunjuk screenshot yang perlu disisipkan:**
   > - Karena grafik sudah dipisah menjadi 4 canvas/figure, minimal ambil screenshot:
   >   1. Grafik **Original + Interpolasi**
   >   2. Grafik **Regresi Polinomial** (data vs kurva model)
   > - Opsional tambahkan:
   >   3. **Residual Plot**
   >   4. **Distribusi Residual**

   **[SISIPKAN SCREENSHOT 2 DI SINI: Grafik Original + Interpolasi]**

   **[SISIPKAN SCREENSHOT 3 DI SINI: Grafik Data Kaggle + Kurva Regresi Polinomial]**

   **[OPSIONAL SCREENSHOT 4: Residual Plot]**

   **[OPSIONAL SCREENSHOT 5: Distribusi Residual]**

   ---

   ### 4.1.3 Parameter Numerik

   Evaluasi parameter numerik dilakukan untuk menilai kualitas model secara kuantitatif.

   - **RMSE (Root Mean Squared Error):** mengukur rata-rata besar error prediksi model terhadap harga aktual.
   - **$R^2$ (Coefficient of Determination):** mengukur proporsi variasi data harga yang dapat dijelaskan model polinomial.

   **Hasil pengujian (isi dengan angka final dari notebook):**

   - RMSE = **1146.357033 USD**
   - $R^2$ = **0.454392** (akurasi model sekitar **45.44%**)
   - Derajat polinomial terbaik = **3**
   - Jumlah data = **20 titik**
   - Missing value yang diinterpolasi = **5 titik (25%)**

   > Jika kamu menjalankan ulang notebook dan angkanya berubah, ganti nilai di atas dengan nilai terbaru.

   **[SISIPKAN SCREENSHOT 6 DI SINI: Panel ringkasan metrik RMSE dan R²]**

   ---

   ## 4.2 Pembahasan dan Interpretasi

   ### 4.2.1 Analisis Akurasi Interpolasi

   Secara umum, Interpolasi Newton berhasil mengisi data yang kosong dengan nilai yang masih mengikuti pola data di sekitarnya. Pada dataset ini, data kosong tidak dibiarkan sebagai `NaN`, sehingga tahap regresi dapat berjalan tanpa gagal komputasi.

   Namun demikian, interpolasi berbasis polinomial memiliki keterbatasan pada kondisi tertentu. Jika derajat polinomial terlalu tinggi atau distribusi titik data tidak merata, dapat muncul lonjakan nilai yang tidak wajar (gejala *Runge's phenomenon*). Oleh karena itu, implementasi ini menggunakan pendekatan yang lebih stabil pada pengisian nilai hilang dan membatasi kompleksitas model agar hasil tetap logis.

   ### 4.2.2 Efisiensi Tren Regresi

   Kurva regresi polinomial berfungsi sebagai penyaring fluktuasi jangka pendek (*noise*) dari pergerakan harga harian di marketplace (misalnya eBay/TCGPlayer). Hasil model menunjukkan tren umum berhasil ditangkap, meskipun masih terdapat deviasi pada beberapa titik ekstrem.

   Nilai $R^2$ sekitar 45% menunjukkan model sudah menangkap sebagian pola pasar, tetapi belum sepenuhnya menjelaskan variasi harga. Hal ini wajar karena harga kartu TCG dipengaruhi banyak faktor eksternal seperti kondisi kartu, permintaan event/turnamen, kelangkaan, dan dinamika komunitas.

   ### 4.2.3 Evaluasi Kinerja Komputasi

   Proses komputasi di Python berlangsung sangat cepat untuk ukuran dataset ini, umumnya di bawah 1 detik untuk tiap eksekusi inti (interpolasi, fitting regresi, dan evaluasi metrik). Dari sisi sumber daya, spesifikasi perangkat dengan RAM 8GB dan prosesor yang telah dijelaskan di Bab III sudah sangat mencukupi untuk analisis numerik ini.

   Kompleksitas perhitungan yang relatif ringan menjadikan pendekatan ini efisien untuk eksperimen berulang, termasuk saat melakukan pencarian derajat polinomial terbaik.

   > **Opsional pelengkap data teknis:**  
   > Tambahkan hasil pengukuran waktu dari `time.perf_counter()` bila ingin menampilkan angka runtime yang lebih formal.

   **[SISIPKAN SCREENSHOT 7 DI SINI: Output runtime / eksekusi cepat dari notebook (opsional)]**

   ---

   ## 4.3 Kendala dan Solusi

   Selama implementasi, terdapat beberapa kendala teknis pada data Kaggle dan proses komputasi:

   1. **Kolom kategori tidak selalu terisi (misalnya `rarity` kosong).**  
      **Solusi:** dibuat mekanisme fallback menggunakan `market_price` valid (`dropna`) untuk membentuk deret data sintetis, sehingga analisis tetap dapat dilanjutkan.

   2. **Banyak nilai `null`/`NaN` pada kolom harga.**  
      **Solusi:** dilakukan pembersihan dengan Pandas (`dropna`, seleksi nilai valid), lalu missing value diisi melalui interpolasi agar pipeline regresi tidak gagal.

   3. **Error saat operasi statistik pada array kosong/all-NaN.**  
      **Solusi:** ditambahkan validasi kondisi sebelum komputasi statistik (`nanmin`, `nanmax`, `nanmean`, `nanstd`) serta fallback ketika data tidak cukup.

   4. **Potensi ketidakstabilan model jika data sangat terbatas.**  
      **Solusi:** dipilih derajat polinomial moderat (hasil terbaik derajat 3) dan evaluasi berbasis RMSE serta $R^2$ untuk mencegah overfitting.

   Dengan penanganan tersebut, pipeline analisis menjadi lebih robust dan tetap menghasilkan output yang bisa diinterpretasikan untuk kebutuhan laporan.

   ---

   ## Catatan Final untuk Penyusunan Dokumen

   - Pastikan semua screenshot memiliki resolusi cukup tinggi agar angka dan label sumbu terbaca.
   - Gunakan penamaan gambar yang konsisten, misalnya:
   - `Gambar_4_1_tabel_komputasi.png`
   - `Gambar_4_2_interpolasi.png`
   - `Gambar_4_3_regresi_polinomial.png`
   - `Gambar_4_4_residual_plot.png`
   - Setelah screenshot dimasukkan, perbarui narasi singkat di bawah masing-masing gambar agar sinkron dengan hasil final eksekusi notebook kamu.
