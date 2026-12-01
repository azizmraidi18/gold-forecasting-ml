"""Métriques de prévision et backtest d'une stratégie de trading journalière."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def forecast_metrics(y_true, y_pred, close_t):
    """Métriques sur le rendement prévu ET sur le prix reconstruit (prix_{t+1} = prix_t * exp(r))."""
    y_true, y_pred, close_t = map(lambda a: np.asarray(a, dtype=float), (y_true, y_pred, close_t))
    err = y_pred - y_true
    price_true = close_t * np.exp(y_true)
    price_pred = close_t * np.exp(y_pred)
    moving = y_true != 0
    return {
        "RMSE rendement (%)": 100 * np.sqrt(np.mean(err ** 2)),
        "MAE rendement (%)": 100 * np.mean(np.abs(err)),
        # R² hors échantillon par rapport à la prévision "rendement = 0" (Campbell & Thompson)
        "R² OOS vs marche aléatoire (%)": 100 * (1 - np.sum(err ** 2) / np.sum(y_true ** 2)),
        # non défini pour un modèle qui ne prévoit jamais de sens (marche aléatoire)
        "Précision directionnelle (%)": (
            np.nan if np.all(y_pred == 0)
            else 100 * np.mean(np.sign(y_pred[moving]) == np.sign(y_true[moving]))
        ),
        "RMSE prix ($)": np.sqrt(np.mean((price_pred - price_true) ** 2)),
        "MAE prix ($)": np.mean(np.abs(price_pred - price_true)),
        "MAPE prix (%)": 100 * np.mean(np.abs(price_pred - price_true) / price_true),
    }


def backtest(position, next_log_return, cost_bps=3.0):
    """Position décidée à la clôture du jour t, appliquée au rendement t -> t+1.

    position : 1 = acheteur, 0 = hors marché, -1 = vendeur.
    cost_bps : coût par changement de position (spread + commission), en points de base.
    """
    index = getattr(next_log_return, "index", None)
    pos = pd.Series(np.asarray(position, dtype=float), index=index)
    simple = pd.Series(np.expm1(np.asarray(next_log_return, dtype=float)), index=index)
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    daily = pos * simple - turnover * cost_bps / 1e4
    equity = (1 + daily).cumprod()
    return daily, equity, turnover


def performance(daily, equity, turnover, position):
    n = len(daily)
    years = n / TRADING_DAYS
    drawdown = equity / equity.cummax() - 1
    active = np.asarray(position) != 0
    std = daily.std()
    return {
        "Rendement total (%)": 100 * (equity.iloc[-1] - 1),
        "Rendement annualisé (%)": 100 * (equity.iloc[-1] ** (1 / years) - 1),
        "Volatilité annualisée (%)": 100 * std * np.sqrt(TRADING_DAYS),
        "Ratio de Sharpe": daily.mean() / std * np.sqrt(TRADING_DAYS) if std > 0 else 0.0,
        "Drawdown max (%)": 100 * drawdown.min(),
        "Jours gagnants (%)": 100 * np.mean(daily[active] > 0) if active.any() else np.nan,
        "Exposition (%)": 100 * active.mean(),
        "Nb changements de position": int((turnover > 0).sum()),
    }


def signal_from_forecast(pred, mode="long_only", threshold=0.0):
    pred = np.asarray(pred, dtype=float)
    long = (pred > threshold).astype(float)
    if mode == "long_only":
        return long
    short = (pred < -threshold).astype(float)
    return long - short


def to_markdown(df, floatfmt=".3f"):
    """Tableau Markdown sans dépendance externe (pour README / RESULTS.md)."""
    cols = [str(c) for c in df.columns]
    lines = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for idx, row in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
