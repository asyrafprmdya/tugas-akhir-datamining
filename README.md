# Klastering Komentar Berulang Debat Pilpres 2024 (TF-IDF + DBSCAN)

Tugas akhir Data Mining. Project ini menguji **pengaruh variasi parameter TF-IDF** terhadap kualitas klastering **DBSCAN** pada komentar YouTube video debat Pilpres 2024.

## Ringkasan

Kolom komentar debat penuh komentar berulang (slogan, seruan "amin", nama kandidat + emoji). Deteksi duplikat eksak tidak cukup karena ejaan dan emoji sering beda tipis. Karena itu dipakai pendekatan unsupervised: TF-IDF untuk representasi teks, DBSCAN untuk mengelompokkan berdasarkan kepadatan.

DBSCAN dikunci, hanya parameter TF-IDF yang divariasikan supaya perbandingannya adil.

| Komponen | Nilai |
|---|---|
| Dataset | 41.918 komentar, sampel 15.000 teks unik (seed = 42) |
| DBSCAN | eps = 0,2 (pembanding 0,3), min_samples = 5, metrik cosine |
| Pembobotan | sample_weight = frekuensi kemunculan teks |
| TF-IDF dasar | max_features = 10.000, norm = l2, sublinear_tf = True |
| Evaluasi | Silhouette Score, Davies-Bouldin Index, jumlah klaster, noise |

### Empat skenario

| Kode | Parameter yang diubah |
|---|---|
| A (Baseline) | ngram (1,1), min_df = 2, max_df = 0,95 |
| S1 | ngram (1,3) |
| S2 | min_df = 5, max_df = 0,15 |
| S3 | token 1 karakter + emoji |

### Hasil utama (eps = 0,2)

| Skenario | Klaster | Silhouette | DBI |
|---|---|---|---|
| A Baseline | 125 | 0,6255 | 0,8841 |
| **S1 n-gram (1,3)** | **172** | **0,8038** | **0,5587** |
| S2 | 127 | 0,6259 | 0,8979 |
| S3 | 116 | 0,2789 | 1,0989 |

S1 terbaik. S3 paling buruk karena angka dan emoji lintas topik bikin klaster tidak kohesif. Catatan: noise masih sekitar 93%, jadi Silhouette dan DBI hanya menilai titik non-noise.

## Struktur Folder

```
.
├── Eksperimen_Parameter_TFIDF_DBSCAN_Lengkap.ipynb
├── dataset_original.csv
├── README.md
└── outputs/
```

Folder `outputs/` dibuat otomatis saat notebook dijalankan.

## Cara Menjalankan

### 1. Persiapan

- Python 3.10 atau lebih baru
- Taruh `dataset_original.csv` satu folder dengan notebook. File ini harus punya kolom `comment_text` dan berencoding UTF-8.

Dataset asli: *Multi-label Sentiment Classification of 2024 Indonesian Presidential Election Comments in YouTube Channel*, Telkom University Dataverse, https://doi.org/10.34820/FK2/X7FPFW

### 2. Install dependensi

```bash
pip install numpy pandas matplotlib scikit-learn Sastrawi jupyter
```

### 3. Jalankan notebook

```bash
jupyter notebook Eksperimen_Parameter_TFIDF_DBSCAN_Lengkap.ipynb
```

Lalu pilih **Run All**. Jalankan sel dari atas ke bawah karena antar sel saling bergantung.

Catatan runtime:
- Stemming Sastrawi lambat pada run pertama. Hasilnya di-cache ke `outputs/stem_cache.json`, jadi run berikutnya jauh lebih cepat.
- Langkah t-SNE di bagian akhir bisa memakan waktu beberapa menit.

## Alur Notebook

1. Library dan konfigurasi (`SEED`, `N_SAMPLE`, `EPS_LIST`, `MIN_SAMPLES`)
2. Load data dan EDA
3. Preprocessing (URL, mention, lowercase, normalisasi singkatan)
4. Penyampelan 15.000 teks unik dengan bobot frekuensi
5. Tokenisasi, stopword, stemming (analisis pendukung)
6. Empat skenario TF-IDF dan evaluasinya
7. K-distance plot
8. DBSCAN pada setiap skenario dan eps
9. Peringkat skenario dan selisih terhadap baseline
10. Inspeksi klaster dan visualisasi t-SNE

## Output

Semua tersimpan di `outputs/`:

| File | Isi |
|---|---|
| `fig_eda.png` | Distribusi panjang dan frekuensi komentar |
| `fig_tahapan_preprocessing.png` | Penyusutan kosakata per tahap |
| `fig_evaluasi_tfidf.png` | Perbandingan matriks TF-IDF |
| `fig_kdistance.png` | K-distance plot per skenario |
| `fig_perbandingan_dbscan.png` | Silhouette, DBI, noise per eps |
| `fig_sebaran_klaster_terbaik.png` | Sebaran klaster t-SNE skenario terbaik |
| `tahapan_preprocessing.csv` | Statistik tiap tahap preprocessing |
| `evaluasi_tfidf.csv` | Metrik matriks TF-IDF |
| `hasil_dbscan.csv` | Hasil lengkap DBSCAN |
| `peringkat_skenario.csv` | Peringkat skenario |
| `delta_skenario.csv` | Selisih tiap skenario terhadap baseline |
| `stem_cache.json` | Cache stemming |

## Mengubah Konfigurasi

Edit sel konfigurasi di bagian atas notebook:

```python
SEED = 42
N_SAMPLE = 15000
EPS_LIST = [0.2, 0.3]
EPS_UTAMA = 0.2
MIN_SAMPLES = 5
```

## Keterbatasan

- Hanya satu sampel data (seed = 42) dan satu nilai variasi per skenario
- Belum ada uji signifikansi statistik
- Proporsi noise masih tinggi
- Label emosi pada dataset asli dihasilkan GPT-3.5, tidak dipakai sebagai ground truth

## Tim

Asyraf Pramudya Azhar AB, Muh Irham Praditya Syukur, Ahmad Fauzan, Dewi Fatmarani Surianto
Program Studi Teknik Komputer, Universitas Negeri Makassar
