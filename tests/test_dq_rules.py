import pandas as pd

from src.dq_rules import validate_input

SAMPLE = "data/sample_input.csv"


def load():
    return pd.read_csv(SAMPLE)


def test_sample_lolos():
    d, errors, _ = validate_input(load())
    assert errors == [] and d is not None


def test_kolom_hilang_ditolak():
    _, errors, _ = validate_input(load().drop(columns=["pm10"]))
    assert errors[0].startswith("G01")


def test_nilai_negatif_ditolak():
    df = load()
    df.loc[0, "o3"] = -5
    _, errors, _ = validate_input(df)
    assert any(e.startswith("G07") for e in errors)


def test_tanggal_bolong_ditolak():
    _, errors, _ = validate_input(load().drop(index=3))
    assert any(e.startswith("G06") for e in errors)


def test_stasiun_asing_ditolak():
    df = load()
    df["stasiun"] = "DKI9 (Tidak Ada)"
    _, errors, _ = validate_input(df)
    assert any(e.startswith("G04") for e in errors)


def test_hari_terakhir_kurang_lengkap_ditolak():
    df = load()
    df.loc[df.index[-1], ["pm25", "pm10"]] = None
    _, errors, _ = validate_input(df)
    assert any(e.startswith("G08") for e in errors)


def test_kolom_turunan_dihitung_ulang():
    d, _, _ = validate_input(load())
    assert (d["max"] == d[["pm25", "pm10", "so2", "co", "o3", "no2"]].max(axis=1)).all()
