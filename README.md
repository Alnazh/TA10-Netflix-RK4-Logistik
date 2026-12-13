# Simulasi Pertumbuhan Pelanggan Netflix - Model Logistik dan Runge-Kutta Orde 4

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?style=flat-square&logo=streamlit)
![SciPy](https://img.shields.io/badge/SciPy-optimize-8CAAE6?style=flat-square&logo=scipy)
![RMSE](https://img.shields.io/badge/RMSE-6,68%20juta-yellowgreen?style=flat-square)
![MAPE](https://img.shields.io/badge/MAPE-2,61%25-yellowgreen?style=flat-square)

Aplikasi web interaktif berbasis Streamlit untuk mensimulasikan pertumbuhan jumlah pelanggan Netflix (kuartal 2019 - 2024) menggunakan **model pertumbuhan logistik** yang diselesaikan dengan **solver Runge-Kutta Orde 4 (RK4) buatan sendiri**, tanpa `scipy.integrate`. Hasil simulasi dibandingkan langsung dengan data riil dari Kaggle. Proyek ini adalah Tugas Akhir 10 (TA-10) mata kuliah Praktikum Pemodelan dan Simulasi.

---

## Fitur Aplikasi

- **Pilihan Seri Data** - Global (total), UCAN, EMEA, LATM, dan APAC
- **Slider Parameter** - ubah $r$ (laju pertumbuhan) dan $K$ (batas jenuh), kurva simulasi berubah langsung
- **Grafik Data vs Simulasi** - data riil (titik) dibandingkan dengan simulasi RK4 (garis)
- **Metrik Error Real-time** - RMSE, MAPE, dan persentase data terakhir terhadap $K$
- **Step Size dan Euler** - pilih $h$ dan bandingkan hasil RK4 dengan metode Euler
- **Proyeksi** - ekstrapolasi model sampai 12 kuartal ke depan (bukan ramalan resmi)
- **Cari Otomatis dan Reset** - optimasi `scipy.optimize.least_squares` untuk mencari parameter terbaik, atau kembali ke nilai hasil tuning notebook
- **Unduh Hasil** - hasil simulasi dalam format CSV

---

## Teknologi

| Komponen | Teknologi |
|---|---|
| Aplikasi Web | Streamlit |
| Solver PDB | RK4 dan Euler buatan sendiri (NumPy) |
| Pencarian Parameter | SciPy (`least_squares`), hanya untuk mencari $r$ dan $K$ |
| Data Processing | Pandas, NumPy |
| Visualisasi | Matplotlib |
| Notebook | Google Colab (Jupyter) |
| Deployment | Streamlit Community Cloud |

---

## Metode

Jumlah pelanggan $y$ (juta orang) pada waktu $t$ (kuartal) dimodelkan dengan persamaan diferensial logistik:

$$
\frac{dy}{dt} = r\,y\left(1-\frac{y}{K}\right), \qquad y(0)=y_0
$$

dengan $r$ adalah laju pertumbuhan per kuartal, $K$ adalah batas jenuh (jumlah pelanggan maksimum menurut model), dan $y_0$ adalah data kuartal pertama (Q1 2019).

Persamaan diselesaikan secara numerik dengan RK4. Pada setiap langkah $h$, empat kemiringan dihitung:

$$
\begin{aligned}
k_1 &= h\,f(t_n,\,y_n) \\
k_2 &= h\,f\!\left(t_n+\tfrac{h}{2},\,y_n+\tfrac{k_1}{2}\right) \\
k_3 &= h\,f\!\left(t_n+\tfrac{h}{2},\,y_n+\tfrac{k_2}{2}\right) \\
k_4 &= h\,f(t_n+h,\,y_n+k_3)
\end{aligned}
$$

$$
y_{n+1} = y_n + \frac{1}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right)
$$

Untuk menguji solver, hasilnya dibandingkan dengan solusi eksak persamaan logistik:

$$
y(t) = \frac{K}{1 + \left(\dfrac{K}{y_0} - 1\right)e^{-rt}}
$$

Kecocokan simulasi dengan data diukur menggunakan RMSE dan MAPE:

$$
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_{\mathrm{sim},i}-y_{\mathrm{data},i}\right)^{2}}
\qquad
\mathrm{MAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_{\mathrm{data},i}-y_{\mathrm{sim},i}}{y_{\mathrm{data},i}}\right|
$$

---

## Dataset

- **Sumber:** [Kaggle - Netflix OTT Revenue And Subscribers (CSV File)](https://www.kaggle.com/datasets/mauryansshivam/netflix-ott-revenue-and-subscribers-csv-file)
- **File asal:** `netflix_revenue_updated.csv`
- **Jumlah data:** 21 baris (kuartal), 31 Maret 2019 sampai 31 Maret 2024
- **Kolom yang dipakai:** `Netflix Streaming Memberships` (Global), `UCAN Members`, `EMEA Members`, `LATM Members`, dan `APAC Members`, masing-masing dibagi 1.000.000 sehingga satuannya juta pelanggan
- **Missing values:** 0
- **File `dataset.csv`:** hasil pembersihan data, dipakai oleh aplikasi (kolom `Date`, `Global`, `UCAN`, `EMEA`, `LATM`, `APAC`)

| Seri | Wilayah |
|---|---|
| Global | Total pelanggan berbayar Netflix |
| UCAN | Amerika Serikat dan Kanada |
| EMEA | Eropa, Timur Tengah, dan Afrika |
| LATM | Amerika Latin |
| APAC | Asia Pasifik |

---

## Hasil

### Verifikasi Solver

Contoh hitung manual pada modul ($\frac{dy}{dt}=0{,}5y$, $y_0=2$, $h=1$) menghasilkan Euler 3,0000 dan RK4 3,2969, sedangkan nilai eksaknya 3,2974.

Ketika $h$ dibagi dua, error Euler turun sekitar 2 kali, sedangkan error RK4 turun sekitar 16 kali. Hasil ini sesuai dengan teori bahwa Euler berorde satu dan RK4 berorde empat.

| h (kuartal) | Error maks Euler | Error maks RK4 | Rasio Euler | Rasio RK4 |
|---|---|---|---|---|
| 2,00 | 2,8270 | 2,17 x 10^-4 | - | - |
| 1,00 | 1,3891 | 1,31 x 10^-5 | 2,04 | 16,60 |
| 0,50 | 0,6888 | 8,02 x 10^-7 | 2,02 | 16,30 |
| 0,25 | 0,3430 | 4,97 x 10^-8 | 2,01 | 16,15 |

### Pencarian Parameter (Global)

| Cara | r | K (juta) | RMSE (juta) |
|---|---|---|---|
| Manual (terbaik dari 6 percobaan) | 0,10 | 290 | 6,84 |
| Grid search | 0,1050 | 283,1 | 6,77 |
| **Optimasi `least_squares`** | **0,0994** | **287,0** | **6,68** |

### Akurasi per Seri

| Seri | r | K (juta) | RMSE (juta) | RMSE (% puncak) | MAPE (%) |
|---|---|---|---|---|---|
| Global | 0,099 | 287,0 | 6,68 | 2,48 | 2,61 |
| UCAN | 0,060 | 85,1 | 1,80 | 2,18 | 2,01 |
| EMEA | 0,137 | 91,7 | 2,93 | 3,20 | 3,30 |
| LATM | 0,120 | 47,7 | 1,33 | 2,78 | 2,80 |
| APAC | 0,149 | 52,9 | 1,05 | 2,22 | 3,21 |

### Interpretasi

- Pelanggan global awalnya tumbuh sekitar 9,9% per kuartal ($r = 0{,}0994$).
- Batas jenuh menurut model adalah sekitar 287 juta pelanggan. Data terakhir (269,6 juta) sudah sekitar 94% dari $K$, sehingga pertumbuhan diperkirakan makin melambat.
- APAC memiliki $r$ terbesar (0,149), sedangkan UCAN terkecil (0,060) karena pelanggannya sudah hampir jenuh.
- Pada EMEA dan LATM, $K$ sama dengan data tertinggi (batas bawah pencarian). Artinya data masih naik cukup cepat dan batas jenuh yang sebenarnya belum terlihat.

---

## Instalasi Lokal

### 1. Clone repository

```bash
git clone https://github.com/Alnazh/TA10-Netflix-RK4-Logistik.git
cd TA10-Netflix-RK4-Logistik
```

### 2. Buat virtual environment

```bash
python -m venv venv

# Windows (PowerShell, jika muncul error execution policy:
# Set-ExecutionPolicy -Scope Process Bypass)
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

> **Catatan:** aplikasi memakai `freq="QE"` pada Pandas, sehingga membutuhkan Pandas 2.2 atau lebih baru.

---

## Struktur Project

```
.
├── app.py                              # Aplikasi Streamlit (model logistik + solver RK4 manual)
├── dataset.csv                         # Jumlah pelanggan per kuartal (juta orang), 21 baris
├── TA10_RK4_Logistik_Netflix.ipynb     # Notebook: pembersihan data, verifikasi, dan tuning
├── requirements.txt                    # Daftar dependensi Python
└── README.md                           # Dokumen ini
```

---

## Menjalankan Notebook

Notebook dijalankan di Google Colab:

1. Buka `TA10_RK4_Logistik_Netflix.ipynb` di Google Colab.
2. Unduh `netflix_revenue_updated.csv` dari Kaggle (tautan di bagian Dataset), lalu unggah ke folder `/content/` pada panel **Files** (jangan masuk ke subfolder `sample_data`).
3. Jika file disimpan di tempat lain, ubah variabel `DATA_PATH` pada bagian 2.
4. Jalankan seluruh sel (**Runtime**, lalu **Run all**).

Alur notebook:

| Bagian | Isi |
|---|---|
| 1 - 3 | Import library, load data, pembersihan dan pemetaan variabel |
| 4 | Model logistik dan solver RK4 buatan sendiri |
| 5 | Verifikasi solver (perbandingan dengan solusi eksak dan Euler) |
| 6 | Tuning parameter: manual, grid search, dan `least_squares` |
| 7 | Seberapa pasti nilai $K$ |
| 8 | Penerapan pada setiap wilayah |
| 9 | Visualisasi akhir, analisis error, dan interpretasi parameter |
| 10 | Kesimpulan dan keterbatasan |

Pada akhir notebook, sel opsional menyimpan `hasil_simulasi_netflix.csv`, `dataset.csv`, dan `parameter_terbaik.json`.

---

## Cara Penggunaan Aplikasi

1. Pilih **seri data** pada panel kiri (Global, UCAN, EMEA, LATM, atau APAC).
2. Geser slider **r** dan **K**. Grafik, RMSE, dan MAPE berubah langsung.
3. Klik **Cari otomatis** untuk mencari $r$ dan $K$ terbaik, atau **Reset** untuk kembali ke nilai hasil tuning notebook.
4. Ubah **step size h** atau centang **Bandingkan dengan metode Euler** untuk melihat perbedaan kedua metode.
5. Geser slider **Proyeksi ke depan** untuk melihat ekstrapolasi sampai 12 kuartal setelah Q1 2024.
6. Buka tab **Data & hasil**, lalu klik tombol unduh untuk menyimpan hasil simulasi sebagai CSV.

---

## Keterbatasan

1. Hanya 21 titik data, sehingga nilai $K$ kurang pasti. Nilai $K$ yang errornya masih dalam 25% dari yang terbaik berkisar 270 sampai 404 juta.
2. Pertumbuhan sempat mendatar pada 2022 lalu menguat lagi pada 2023 - 2024, sedangkan kurva logistik hanya melambat. Simulasi pelanggan global pada kuartal terakhir lebih rendah sekitar 15 juta, dan proyeksi kemungkinan terlalu rendah.
3. Faktor luar (harga, kebijakan akun, persaingan) tidak dimodelkan.
4. Proyeksi hanyalah ekstrapolasi model dengan parameter yang dipilih, bukan ramalan resmi.
