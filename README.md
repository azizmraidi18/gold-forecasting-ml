# Prévision du prix de l'or (XAU/USD) : statistiques, machine learning et deep learning

*Gold price forecasting with ARIMA, tree-based models and recurrent neural networks (RNN, LSTM, GRU, CNN-LSTM), evaluated with a trading backtest.*

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-yellow) ![License](https://img.shields.io/badge/licence-MIT-green)

Ce projet compare **10 approches** pour prédire le rendement journalier de l'or, puis transforme chaque prévision en **stratégie de trading** testée sur une période jamais vue pendant l'entraînement, avec frais de transaction.

| Famille | Modèles |
|---|---|
| Baselines | Marche aléatoire, momentum naïf |
| Statistique | ARIMA(1,0,1) |
| Machine learning | Ridge, Random Forest, Gradient Boosting |
| Deep learning | SimpleRNN, LSTM, GRU, CNN-LSTM |
| Stratégies de référence | Buy & Hold, tendance EMA 50/200 |

## Points clés de la méthodologie

- **Cible : le rendement du lendemain, pas le prix.** Recopier le prix de la veille donne déjà une erreur très faible sur le prix ; les modèles sont donc jugés face à la **marche aléatoire** (R² hors échantillon) et sur leur **précision directionnelle**.
- **Découpage chronologique** : train (2010 à 2021), validation (2022 à 2023), test (2024 à aujourd'hui). Aucune donnée future n'est utilisée pour entraîner ou régler les modèles.
- **Pas de fuite d'information** : normalisation ajustée sur le train uniquement, variables calculées uniquement avec les prix connus à la clôture du jour.
- **Deep learning régularisé** : Dropout, EarlyStopping sur la validation, ReduceLROnPlateau.
- **Comparaison équitable** : les 10 modèles sont évalués sur exactement les mêmes jours de test.
- **Backtest réaliste** : position décidée à la clôture et appliquée au jour suivant, frais par changement de position, test de sensibilité aux frais (0 à 10 points de base).

## Résultats

Les tableaux complets sont générés dans [`results/RESULTS.md`](results/RESULTS.md) à chaque exécution du notebook. Extrait de la dernière exécution (test du 2024-01-02 au 2026-11-30, 733 jours, une graine par modèle, frais de 3 pb) :

| | R² hors échantillon (%) | Sharpe | Rendement total (%) | Drawdown max (%) |
|---|---|---|---|---|
| Buy & Hold | n/a | 0.97 | 74.91 | -33.90 |
| Tendance EMA 50/200 | n/a | 0.97 | 70.08 | -33.67 |
| Random Forest | 0.294 | 0.97 | 50.44 | -14.88 |
| LSTM | -0.276 | 0.97 | 47.20 | -23.88 |
| ARIMA(1,0,1) | 0.254 | 0.94 | 57.61 | -33.35 |
| CNN-LSTM | 0.264 | 0.85 | 58.37 | -38.16 |

**Ce qu'on observe :**
- Aucun modèle ne bat clairement la marche aléatoire : les R² hors échantillon vont de -1,96 % à +0,29 %, des écarts qui ressemblent à du bruit.
- Aucune stratégie ne dépasse le Buy & Hold en ratio de Sharpe (0,97 au mieux pour tous). Le Random Forest et le LSTM ont un drawdown plus faible, mais parce qu'ils ne sont investis qu'environ 54 % du temps, et ils gagnent moins.
- L'avantage apparent des modèles qui changent souvent de position disparaît avec les frais : le Sharpe du Random Forest passe de 1,20 sans frais à 0,97 à 3 pb.
- Une seule graine, un seul découpage et un seul régime de marché : ces résultats ne prouvent pas qu'un modèle soit meilleur qu'un autre (voir la conclusion du notebook).

| Métriques de prévision | Backtest sur la période de test |
|---|---|
| ![](results/figures/05_metriques.png) | ![](results/figures/07_backtest.png) |

<details>
<summary>Autres figures</summary>

![](results/figures/01_prix.png)
![](results/figures/02_rendements.png)
![](results/figures/03_importance_rf.png)
![](results/figures/04_apprentissage.png)
![](results/figures/06_predictions_prix.png)
![](results/figures/08_sensibilite_frais.png)
</details>

## Structure

```
gold-forecasting-ml/
├── gold_forecasting.ipynb   # notebook principal : analyse, modèles, backtest, conclusion
├── src/
│   ├── data.py              # chargement (CSV MetaTrader 5 ou Yahoo Finance)
│   ├── features.py          # variables, découpage chronologique, séquences
│   ├── models.py            # baselines, ARIMA, modèles scikit-learn, réseaux Keras
│   └── evaluation.py        # métriques de prévision, backtest, performance
├── data/                    # données (non versionnées)
├── results/                 # figures et tableaux générés
└── requirements.txt
```

## Lancer le projet

```bash
git clone https://github.com/azizmraidi18/gold-forecasting-ml.git
cd gold-forecasting-ml
python -m venv .venv && .venv/Scripts/activate   # Windows ; sous Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook gold_forecasting.ipynb
```

Testé avec Python 3.12 et TensorFlow 2.22. L'exécution complète du notebook prend environ 2 minutes sur CPU.

Par défaut, les données journalières du contrat à terme sur l'or (GC=F) sont téléchargées depuis Yahoo Finance. Pour utiliser les données de ton courtier, exporte les barres journalières XAUUSD depuis MetaTrader 5 et place le fichier dans `data/xauusd_d1.csv` (voir [`data/README.md`](data/README.md)).

## Limites et pistes

- Un seul découpage train / test : une validation *walk-forward* (ré-entraînement glissant) serait plus robuste.
- Une seule graine aléatoire par réseau : moyenner plusieurs entraînements réduirait la variance des résultats.
- Uniquement des variables tirées du prix de l'or : le dollar index, les taux réels ou le VIX pourraient apporter de l'information.
- Prévoir la volatilité plutôt que le rendement est souvent plus fructueux.

## Avertissement

Projet éducatif. Les résultats passés ne préjugent pas des résultats futurs, et rien ici ne constitue un conseil en investissement.

## Licence

MIT
