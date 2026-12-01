"""Latih ulang model final dan simpan beserta metadata.

Jalankan dari folder proyek:  python train.py
"""
import json
from datetime import date

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dq_rules import POL
from src.features import build_training_table

TEST_START = "2024-01-01"

clean = pd.read_csv("data/ispu_clean.csv", parse_dates=["tanggal"])
feat = build_training_table(clean)
NUM = [c for c in feat.columns if c not in ["tanggal", "stasiun", "target"]]
CAT = ["stasiun"]


def make_model():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])


# 1) Evaluasi ulang dengan split waktu yang sama seperti notebook
tr, te = feat[feat.tanggal < TEST_START], feat[feat.tanggal >= TEST_START]
m = make_model().fit(tr[NUM + CAT], tr["target"])
pred = m.predict(te[NUM + CAT])
metrics = {
    "macro_f1": round(f1_score(te["target"], pred, average="macro"), 3),
    "recall_tidak_sehat": round(recall_score(te["target"], pred, labels=["TIDAK SEHAT+"], average="macro"), 3),
}
print("Evaluasi test 2024-2025:", metrics)

# 2) Model final dilatih ulang dengan SEMUA data
final = make_model().fit(feat[NUM + CAT], feat["target"])

# Ambang outlier dari data training (dipakai DQ gate sebagai warning)
q1, q3 = clean[POL].quantile(0.25), clean[POL].quantile(0.75)
outlier_upper = (q3 + 3 * (q3 - q1)).round(2).to_dict()

bundle = {
    "model": final, "num": NUM, "cat": CAT, "outlier_upper": outlier_upper,
    "meta": {"version": "1.0", "trained_on": str(date.today()),
             "data_range": f"{feat.tanggal.min().date()} s.d. {feat.tanggal.max().date()}",
             "n_rows": len(feat), "test_metrics": metrics},
}
joblib.dump(bundle, "models/model_ispu_lr.joblib")
with open("models/model_card.json", "w") as f:
    json.dump(bundle["meta"], f, indent=2)
print("Model tersimpan:", bundle["meta"])
