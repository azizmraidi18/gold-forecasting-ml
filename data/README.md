# Données

Le notebook utilise `data/xauusd_d1.csv` s'il existe, sinon il télécharge le contrat à terme sur l'or (GC=F) depuis Yahoo Finance et l'enregistre ici.

## Utiliser les données de MetaTrader 5
1. Dans MetaTrader 5, appuie sur **Ctrl+U** (Symboles), puis ouvre l'onglet **Barres**.
2. Choisis **XAUUSD**, la période **D1** et une date de début (par exemple 2010.01.01), puis clique sur **Requête**.
3. Clique sur **Exporter les barres** et enregistre le fichier sous `data/xauusd_d1.csv`.

Le format d'export MetaTrader (colonnes `<DATE> <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> <VOL> <SPREAD>`) est reconnu automatiquement.

Les fichiers CSV ne sont pas versionnés (voir `.gitignore`).
