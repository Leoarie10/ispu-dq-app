"""Feature engineering yang sama untuk training dan aplikasi."""
import pandas as pd

from src.dq_rules import POL

KELAS = {"BAIK": "BAIK", "SEDANG": "SEDANG", "TIDAK SEHAT": "TIDAK SEHAT+",
         "SANGAT TIDAK SEHAT": "TIDAK SEHAT+", "BERBAHAYA": "TIDAK SEHAT+"}
ORDINAL = {"BAIK": 0, "SEDANG": 1, "TIDAK SEHAT+": 2}


def compute_features(data):
    """Hitung fitur per stasiun per hari. Kolom 'target' = kategori BESOK."""
    out = []
    for st, g in data.groupby("stasiun"):
        g = g.set_index("tanggal").sort_index().asfreq("D")   # hari hilang jadi baris kosong
        f = pd.DataFrame(index=g.index)
        f["stasiun"] = st
        for p in POL:
            f[p] = g[p]
            f[f"{p}_lag1"] = g[p].shift(1)
            f[f"{p}_roll3"] = g[p].rolling(3, min_periods=2).mean()
        f["ispu_max"] = g["max"]
        f["ispu_max_lag1"] = g["max"].shift(1)
        f["ispu_max_roll7"] = g["max"].rolling(7, min_periods=4).mean()
        kelas_t = g["categori"].map(KELAS)
        f["kelas_hari_ini"] = kelas_t.map(ORDINAL)
        f["bulan"] = f.index.month
        f["hari"] = f.index.dayofweek
        f["target"] = kelas_t.shift(-1)
        f = f[kelas_t.notna()]
        out.append(f)
    return pd.concat(out).rename_axis("tanggal").reset_index()


def build_training_table(clean, start="2021-01-01"):
    """Tabel training: hanya baris yang punya target (kategori besok)."""
    f = compute_features(clean[clean["tanggal"] >= start])
    return f[f["target"].notna()].reset_index(drop=True)


def build_inference_row(validated):
    """Fitur untuk hari terakhir input, dipakai memprediksi besok."""
    return compute_features(validated).iloc[[-1]]
