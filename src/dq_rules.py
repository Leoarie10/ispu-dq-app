"""Aturan Data Quality untuk input harian ISPU (DQ gate sebelum prediksi)."""
import numpy as np
import pandas as pd

POL = ["pm25", "pm10", "so2", "co", "o3", "no2"]
REQUIRED_COLS = ["tanggal", "stasiun"] + POL
STASIUN_OK = {
    "DKI1 (Bunderan HI)", "DKI2 (Kelapa Gading)", "DKI3 (Jagakarsa)",
    "DKI4 (Lubang Buaya)", "DKI5 (Kebon Jeruk)",
}
MIN_DAYS = 7          # jendela rata-rata 7 hari
MIN_FILLED = 0.75     # ambang data valid Permen LHK 14/2020


def ispu_category(v):
    """Kategori ISPU dari nilai max (Permen LHK 14/2020)."""
    v = pd.Series(v)
    return pd.Series(np.select(
        [v <= 50, v <= 100, v <= 200, v <= 300, v > 300],
        ["BAIK", "SEDANG", "TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"], default=None),
        index=v.index)


def validate_input(df, outlier_upper=None):
    """Jalankan DQ gate.

    Mengembalikan (data_bersih, errors, warnings).
    errors   -> input DITOLAK, prediksi tidak dijalankan.
    warnings -> input diterima, tetapi pengguna diberi catatan.
    """
    errors, warnings = [], []

    # G01 Validity: kolom wajib
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return None, [f"G01 Kolom wajib tidak ada: {', '.join(missing)}"], warnings
    d = df[REQUIRED_COLS].copy()

    # G02 Validity: format tanggal
    d["tanggal"] = pd.to_datetime(d["tanggal"], errors="coerce")
    if d["tanggal"].isna().any():
        errors.append(f"G02 {int(d['tanggal'].isna().sum())} tanggal tidak bisa dibaca (format YYYY-MM-DD)")

    # G03 Validity: nilai polutan harus angka
    for p in POL:
        before = d[p].notna().sum()
        d[p] = pd.to_numeric(d[p], errors="coerce")
        if d[p].notna().sum() < before:
            errors.append(f"G03 Kolom {p} berisi nilai yang bukan angka")

    # G04 Validity: stasiun terdaftar dan hanya satu
    stations = set(d["stasiun"].dropna().unique())
    if not stations or not stations <= STASIUN_OK:
        errors.append(f"G04 Stasiun tidak dikenal: {', '.join(map(str, stations - STASIUN_OK)) or 'kosong'}")
    elif len(stations) > 1:
        errors.append("G04 File hanya boleh berisi satu stasiun")

    if errors:
        return None, errors, warnings
    d = d.sort_values("tanggal").reset_index(drop=True)

    # G05 Uniqueness: tanggal tidak boleh dobel
    if d["tanggal"].duplicated().any():
        errors.append("G05 Ada tanggal yang muncul lebih dari sekali")

    # G06 Completeness: minimal 7 hari berurutan
    if len(d) < MIN_DAYS:
        errors.append(f"G06 Butuh minimal {MIN_DAYS} hari data, input hanya {len(d)} hari")
    elif (d["tanggal"].diff().dt.days.iloc[1:] != 1).any():
        errors.append("G06 Tanggal harus berurutan tanpa hari yang hilang")

    # G07 Validity: rentang nilai 0-500
    out_range = (d[POL] < 0) | (d[POL] > 500)
    if out_range.any().any():
        cols = out_range.any()[lambda s: s].index.tolist()
        errors.append(f"G07 Nilai di luar rentang ISPU 0-500 pada kolom: {', '.join(cols)}")

    # G08 Completeness: hari terakhir >= 75% parameter terisi
    filled_last = d[POL].iloc[-1].notna().mean()
    if filled_last < MIN_FILLED:
        errors.append(f"G08 Hari terakhir hanya {filled_last:.0%} parameter terisi (minimal 75%)")

    # W01 Completeness: hari lain < 75% terisi
    low = (d[POL].notna().mean(axis=1) < MIN_FILLED).iloc[:-1]
    if low.any():
        warnings.append(f"W01 {int(low.sum())} hari sebelumnya memiliki < 75% parameter terisi")

    # W02 Accuracy: outlier ekstrem (ambang dari data training)
    if outlier_upper is not None:
        hi = (d[POL] > pd.Series(outlier_upper)).any(axis=1)
        if hi.any():
            warnings.append(f"W02 {int(hi.sum())} hari memiliki nilai sangat tinggi (outlier). Mohon cek ulang sensor")

    if errors:
        return None, errors, warnings

    # Kolom turunan selalu dihitung ulang (sama dengan cleansing C4)
    d["max"] = d[POL].max(axis=1)
    d["critical"] = d[POL].idxmax(axis=1).str.upper()
    d["categori"] = ispu_category(d["max"]).values
    return d, errors, warnings
