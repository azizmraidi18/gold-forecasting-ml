# Résultats (période de test : 2024-01-02 -> 2026-11-30, 733 jours)

Données : 2010-01-04 -> 2026-12-01 | fenêtre 30 jours | frais 3 pb par changement de position

## Prévision du rendement du lendemain
| | RMSE rendement (%) | MAE rendement (%) | R² OOS vs marche aléatoire (%) | Précision directionnelle (%) | RMSE prix ($) | MAE prix ($) | MAPE prix (%) |
|---|---|---|---|---|---|---|---|
| RandomForest | 1.426 | 1.012 | 0.294 | 54.309 | 57.518 | 36.884 | 1.013 |
| Ridge | 1.427 | 1.019 | 0.282 | 51.300 | 57.551 | 37.195 | 1.020 |
| CNN-LSTM | 1.427 | 1.014 | 0.264 | 54.446 | 57.615 | 36.981 | 1.015 |
| ARIMA(1,0,1) | 1.427 | 1.015 | 0.254 | 54.036 | 57.585 | 37.016 | 1.016 |
| Marche aléatoire | 1.429 | 1.017 | 0.000 | nan | 57.638 | 37.081 | 1.018 |
| LSTM | 1.431 | 1.018 | -0.276 | 53.078 | 57.735 | 37.161 | 1.019 |
| GRU | 1.435 | 1.017 | -0.917 | 50.068 | 58.049 | 37.157 | 1.019 |
| SimpleRNN | 1.438 | 1.022 | -1.324 | 52.120 | 58.119 | 37.297 | 1.023 |
| GradientBoosting | 1.442 | 1.028 | -1.962 | 51.300 | 58.034 | 37.464 | 1.029 |
| Momentum naïf | 2.060 | 1.520 | -107.854 | 47.196 | 82.609 | 55.761 | 1.521 |

## Backtest des stratégies (long-only)
| | Rendement total (%) | Rendement annualisé (%) | Volatilité annualisée (%) | Ratio de Sharpe | Drawdown max (%) | Jours gagnants (%) | Exposition (%) | Nb changements de position |
|---|---|---|---|---|---|---|---|---|
| Tendance EMA 50/200 | 70.08 | 20.03 | 21.07 | 0.97 | -33.67 | 55.49 | 90.72 | 4.00 |
| LSTM | 47.20 | 14.21 | 14.83 | 0.97 | -23.88 | 57.76 | 53.62 | 23.00 |
| RandomForest | 50.44 | 15.07 | 15.81 | 0.97 | -14.88 | 58.56 | 54.98 | 361.00 |
| Buy & Hold | 74.91 | 21.19 | 22.52 | 0.97 | -33.90 | 55.25 | 100.00 | 1.00 |
| ARIMA(1,0,1) | 57.61 | 16.93 | 18.47 | 0.94 | -33.35 | 56.59 | 67.26 | 316.00 |
| CNN-LSTM | 58.37 | 17.12 | 21.24 | 0.85 | -38.16 | 55.16 | 92.50 | 37.00 |
| GRU | 45.25 | 13.69 | 18.26 | 0.79 | -32.17 | 53.67 | 72.44 | 73.00 |
| SimpleRNN | 26.93 | 8.54 | 14.12 | 0.65 | -13.33 | 57.56 | 42.43 | 293.00 |
| Ridge | 25.28 | 8.06 | 14.62 | 0.60 | -26.72 | 56.61 | 47.48 | 235.00 |
| GradientBoosting | 19.40 | 6.29 | 15.79 | 0.47 | -18.77 | 56.14 | 52.25 | 365.00 |
| Momentum naïf | -11.48 | -4.11 | 17.09 | -0.16 | -38.46 | 51.97 | 55.39 | 387.00 |

## En bref
- Meilleur R² hors échantillon : **RandomForest** (0.294 %)
- Meilleure stratégie issue d'un modèle : **LSTM** (Sharpe 0.97, rendement 47.2 %, drawdown max -23.9 %)
- Buy & Hold : Sharpe 0.97, rendement 74.9 %, drawdown max -33.9 %
