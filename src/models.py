"""Modèles de prévision du rendement du lendemain."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


# ---------------------------------------------------------------- baselines
def naive_zero(n):
    """Marche aléatoire : le meilleur prix de demain est le prix d'aujourd'hui (rendement prévu = 0)."""
    return np.zeros(n)


def naive_momentum(last_returns):
    """Le rendement de demain = celui d'aujourd'hui."""
    return np.asarray(last_returns, dtype=float)


# ---------------------------------------------------------------- ARIMA
def arima_forecast(returns, train_end, order=(1, 0, 1)):
    """ARIMA ajusté sur le train, puis prévision à un pas sur toute la série (mêmes paramètres).

    `returns` : rendements log journaliers indexés par date.
    Renvoie une Series : valeur au jour t = prévision du rendement t -> t+1.
    """
    import warnings

    from statsmodels.tsa.arima.model import ARIMA

    values = returns.values
    n_train = int((returns.index < pd.Timestamp(train_end)).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(values[:n_train], order=order).fit()
        full = fitted.apply(values)
    one_step = pd.Series(full.predict(), index=returns.index)  # prévision de r_t sachant le passé
    return one_step.shift(-1), fitted  # au jour t : prévision de r_{t+1}


# ---------------------------------------------------------------- machine learning
def sklearn_models(seed=42):
    return {
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=6, min_samples_leaf=30, n_jobs=-1, random_state=seed
        ),
        "GradientBoosting": HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed
        ),
    }


# ---------------------------------------------------------------- deep learning
DL_KINDS = ["SimpleRNN", "LSTM", "GRU", "CNN-LSTM"]


def build_dl(kind, window, n_features, units=64, dropout=0.2, lr=1e-3):
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(window, n_features))
    if kind == "SimpleRNN":
        x = layers.SimpleRNN(units, return_sequences=True)(inp)
        x = layers.Dropout(dropout)(x)
        x = layers.SimpleRNN(units // 2)(x)
    elif kind == "LSTM":
        x = layers.LSTM(units, return_sequences=True)(inp)
        x = layers.Dropout(dropout)(x)
        x = layers.LSTM(units // 2)(x)
    elif kind == "GRU":
        x = layers.GRU(units, return_sequences=True)(inp)
        x = layers.Dropout(dropout)(x)
        x = layers.GRU(units // 2)(x)
    elif kind == "CNN-LSTM":
        x = layers.Conv1D(32, kernel_size=3, padding="causal", activation="relu")(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.LSTM(units // 2)(x)
    else:
        raise ValueError(f"Modèle inconnu : {kind}")
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(1)(x)

    model = keras.Model(inp, out, name=kind.replace("-", "_"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


def train_dl(model, X_train, y_train, X_val, y_val, epochs=100, batch_size=64):
    from tensorflow import keras

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]
    return model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
        batch_size=batch_size, callbacks=callbacks, verbose=0,
    )
