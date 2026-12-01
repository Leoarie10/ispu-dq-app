# Prediksi Kategori ISPU Besok dengan Data Quality Gate

Proyek portofolio Data Quality: menilai dan memperbaiki kualitas data ISPU (Indeks Standar Pencemar Udara) DKI Jakarta, lalu memakai data bersih untuk memprediksi kategori kualitas udara hari berikutnya. Aplikasi menolak input yang tidak lolos aturan Data Quality sebelum prediksi dijalankan.

## Sumber data
- ISPU 5 stasiun pemantau (SPKU) DKI Jakarta, 2010 s.d. Februari 2025.
- Sumber asli: Satu Data Jakarta, melalui Kaggle (senadu34, "Air Quality Index in Jakarta").
- Acuan kategori dan ambang data valid: Permen LHK No. 14 Tahun 2020.

## Alur proyek
1. **Profiling dan DQ Rules Catalog**: 12 aturan pada 6 dimensi kualitas data.
2. **Cleansing**: 6 langkah tercatat di log, nilai asli disimpan untuk audit.
3. **Feature engineering**: target = kategori ISPU besok (menghindari target leakage).
4. **Modeling**: split berdasarkan waktu, dibandingkan dengan baseline.
5. **Packaging**: aturan DQ dan fitur sebagai modul Python, dengan unit test.
6. **Deployment**: aplikasi Streamlit dengan DQ Gate.

## Hasil utama
| Dimensi | Sebelum | Sesudah |
|---|---|---|
| Completeness | 89,45% | 98,11% |
| Validity | 97,62% | 100% |
| Consistency | 98,65% | 100% |
| Uniqueness | 100% | 100% |
| Accuracy | 97,34% | 97,13% |

Model Logistic Regression (test 2024 s.d. Februari 2025): macro F1 0,537, recall TIDAK SEHAT+ 0,581 (baseline "besok = hari ini": 0,313).

## DQ Gate pada aplikasi
| Kode | Dimensi | Aturan | Akibat |
|---|---|---|---|
| G01 | Validity | Kolom wajib tersedia | Ditolak |
| G02 | Validity | Format tanggal valid | Ditolak |
| G03 | Validity | Nilai polutan berupa angka | Ditolak |
| G04 | Validity | Satu stasiun yang terdaftar | Ditolak |
| G05 | Uniqueness | Tanggal tidak dobel | Ditolak |
| G06 | Completeness | Minimal 7 hari berurutan | Ditolak |
| G07 | Validity | Nilai dalam rentang 0-500 | Ditolak |
| G08 | Completeness | Hari terakhir minimal 75% parameter terisi | Ditolak |
| W01 | Completeness | Hari sebelumnya kurang dari 75% terisi | Peringatan |
| W02 | Accuracy | Nilai outlier ekstrem | Peringatan |

## Menjalankan secara lokal
```
pip install -r requirements.txt
python train.py
python -m pytest -q tests
streamlit run app.py
```

## Struktur folder
```
app.py                 aplikasi Streamlit
train.py               latih ulang model dan simpan model card
src/dq_rules.py        aturan DQ Gate
src/features.py        feature engineering (dipakai training dan aplikasi)
tests/                 unit test aturan DQ
data/                  data bersih dan contoh input
models/                model terlatih dan model card
```

## Keterbatasan
- Data tahun 2022 tidak tersedia di file per stasiun dan dicatat sebagai known gap.
- Dataset tidak memuat data cuaca (angin, hujan), padahal faktor ini berpengaruh besar pada polusi esok hari.
- Model menghasilkan cukup banyak peringatan palsu (precision TIDAK SEHAT+ 0,22).
