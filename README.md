# JenaCast · Prévoir la température à une heure

**Un LSTM fait-il mieux que reprendre la dernière température connue ?** À Jena, sur les 8 697 heures évaluables de 2016, le modèle réduit l’erreur absolue moyenne de **41,0 %**. Il reste sensible aux changements brusques.

![Explorateur de prévisions de JenaCast](results/preview.png)

**Essayer en 10 secondes** — Télécharger le dépôt, extraire les fichiers et ouvrir [index.html](index.html) dans un navigateur. Choisir une date, survoler la courbe ou ouvrir la plus grande erreur. Les prévisions historiques sont intégrées au fichier. Aucun serveur requis.

## Résultats sur l’année de test

| Méthode | Erreur absolue moyenne | Racine de l’erreur quadratique moyenne | Biais moyen |
|---|---:|---:|---:|
| Persistance | 0,692 °C | 0,978 °C | +0,001 °C |
| **LSTM** | **0,408 °C** | **0,605 °C** | +0,038 °C |

La persistance prédit à chaque heure la dernière mesure disponible. Les deux méthodes sont évaluées aux mêmes dates. Le gain relatif vaut 1 − MAE du LSTM / MAE de persistance. Le biais est la moyenne des prévisions moins les mesures.

**Le 24 juin à 18 h**, la température tombe de 33,89 à 25,81 °C. Le réseau prévoit 33,18 °C. Cette erreur de 7,37 °C montre pourquoi la moyenne seule décrit mal les changements rapides. Le 95ᵉ percentile des erreurs absolues est de 1,20 °C.

[Prévisions individuelles](results/predictions.csv) · [Métriques](results/metrics.json) · [Protocole et état de l’art](METHODE.md)

## Reproduire une prévision

Python 3.12, PyTorch CPU. Depuis la racine du dépôt, sous Windows PowerShell, créer et activer un environnement.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Sous Linux ou macOS, utiliser `source .venv/bin/activate` après la création. Sur Linux ou Windows avec CPU, les commandes suivantes installent les dépendances et chargent les poids fournis. Sur macOS, sauter la première ligne.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python predict.py example.csv
python -m unittest discover -s tests -v
```

Résultat attendu pour le 15 juin 2016 à minuit **14,55 °C**. La température observée était de 14,32 °C. Pour un autre essai, conserver les colonnes, les unités et les 13 heures consécutives du fichier [example.csv](example.csv).

## Réentraîner et reconstruire la démo

```bash
python train.py
python render.py
```

Le premier script télécharge Jena Climate et vérifie son empreinte. Il remplace les poids, les prévisions et les statistiques dans `results/`. Le second régénère la figure et la page autonome. La capture et les valeurs du README décrivent l’expérience publiée. Des écarts mineurs sont possibles selon le matériel.

![Évolution de la température et des erreurs pendant l’entraînement](results/training.png)

## Organisation

| Fichier | Rôle |
|---|---|
| [climate.py](climate.py) | Nettoyage, variables temporelles et fenêtres |
| [train.py](train.py) | LSTM, sélection sur validation et évaluation |
| [predict.py](predict.py) | Inférence avec le modèle sauvegardé |
| [render.py](render.py) et [template.html](template.html) | Graphiques et explorateur hors ligne |
| [tests](tests) | Vérification des dates, du calcul des scores et de l’inférence |
| [Workflow GitHub Actions](.github/workflows/tests.yml) | Exécution des tests à chaque push et pull request |

Projet académique d’apprentissage automatique · UMMTO · Spécialité Réseaux · 2025–2026.
