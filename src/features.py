"""Construction des variables explicatives, découpage chronologique et séquences."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Variables utilisées par les réseaux récurrents (une séquence de `window` jours)
SEQ_FEATURES = ["ret", "range", "dist_ema20", "dist_ema50", "rsi14", "vol20"]
# Variables des modèles tabulaires : les mêmes + les rendements des jours précédents
TAB_FEATURES = SEQ_FEATURES + ["ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4"]


def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def build_features(df, warmup=60):
    """Toutes les variables du jour t n'utilisent que des prix connus à la clôture du jour t.

    La cible `target` est le rendement logarithmique du jour suivant (t -> t+1).
    """
    c = df["close"]
    out = pd.DataFrame(index=df.index)
    out["close"] = c
    out["ret"] = np.log(c).diff()
    out["range"] = (df["high"] - df["low"]) / c
    out["dist_ema20"] = c / c.ewm(span=20, adjust=False).mean() - 1
    out["dist_ema50"] = c / c.ewm(span=50, adjust=False).mean() - 1
    out["rsi14"] = rsi(c) / 100
    out["vol20"] = out["ret"].rolling(20).std()
    for k in range(1, 5):
        out[f"ret_lag{k}"] = out["ret"].shift(k)
    # Indicateurs du robot MT5 (tendance EMA 50/200), utilisés comme stratégie de référence
    out["ema50"] = c.ewm(span=50, adjust=False).mean()
    out["ema200"] = c.ewm(span=200, adjust=False).mean()
    out["target"] = out["ret"].shift(-1)
    return out.iloc[warmup:].dropna()


def split_masks(index, val_start, test_start):
    """Découpage chronologique train / validation / test (jamais de mélange dans le temps)."""
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    train = index < val_start
    val = (index >= val_start) & (index < test_start)
    test = index >= test_start
    return train, val, test


def scale(feat, columns, train_mask):
    """Standardisation ajustée UNIQUEMENT sur le train (pas de fuite d'information du futur)."""
    scaler = StandardScaler().fit(feat.loc[train_mask, columns])
    return scaler.transform(feat[columns]), scaler


def make_sequences(matrix, window):
    """X[i] = les `window` jours se terminant au jour i (inclus).

    Renvoie un tableau (n - window + 1, window, n_features) aligné sur les dates [window-1:].
    """
    windows = np.lib.stride_tricks.sliding_window_view(matrix, (window, matrix.shape[1]))
    return windows[:, 0].astype("float32")
