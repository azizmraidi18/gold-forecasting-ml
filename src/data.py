"""Chargement des données journalières de l'or.

Deux sources possibles :
1. un fichier CSV local (export MetaTrader 5 ou CSV classique) ;
2. sinon, téléchargement automatique depuis Yahoo Finance (contrat à terme GC=F).
"""
from pathlib import Path

import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


def load_gold(csv_path="data/xauusd_d1.csv", start="2010-01-01", ticker="GC=F"):
    """Renvoie un DataFrame OHLCV journalier indexé par date."""
    path = Path(csv_path)
    if path.exists():
        df = _read_csv(path)
        source = f"fichier local {path}"
    else:
        df = _download_yahoo(ticker, start)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
        source = f"Yahoo Finance ({ticker}), sauvegardé dans {path}"

    df = df[~df.index.duplicated()].sort_index()
    df = df[df["close"] > 0].dropna(subset=["open", "high", "low", "close"])
    # La barre du jour est incomplète tant que la séance n'est pas finie : on l'écarte,
    # sinon elle devient la cible du dernier jour et les résultats changent à chaque exécution.
    df = df[df.index < pd.Timestamp.today().normalize()]
    print(f"Données : {source} | {len(df)} jours | {df.index[0].date()} -> {df.index[-1].date()}")
    return df


def _download_yahoo(ticker, start):
    import yfinance as yf

    df = yf.download(ticker, start=start, auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("Téléchargement vide : vérifie ta connexion internet ou fournis un CSV.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df[COLUMNS]


def _read_csv(path):
    raw = path.read_bytes()
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200] else "utf-8-sig"
    first_line = raw.decode(encoding, errors="ignore").splitlines()[0]

    if first_line.startswith("<"):  # export MetaTrader 5 : <DATE> <OPEN> <HIGH> ...
        df = pd.read_csv(path, sep="\t", encoding=encoding)
        df.columns = [c.strip("<>").lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"], format="%Y.%m.%d")
        df = df.set_index("date")
        if "vol" in df.columns and df["vol"].sum() > 0:
            df["volume"] = df["vol"]
        else:
            df["volume"] = df.get("tickvol", 0)
    else:  # CSV classique : date en première colonne
        df = pd.read_csv(path, index_col=0, parse_dates=True, encoding=encoding)
        df.columns = [c.lower() for c in df.columns]
        if "volume" not in df.columns:
            df["volume"] = 0
    df.index.name = "date"
    return df[COLUMNS].astype(float)
