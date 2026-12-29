# Du relevé météo à la prévision

## 1. Pourquoi l’ordre des mesures compte

Une série temporelle associe chaque mesure à une date. Une température de 15 °C a des implications différentes après une hausse matinale ou pendant une baisse nocturne. Le rythme quotidien, les saisons et les observations récentes renseignent sur la suite. Pour simuler une prévision réelle, le modèle apprend sur les années antérieures et reçoit uniquement les observations disponibles à la date de prévision.

Cette approche s’applique aussi à la charge d’un serveur pour anticiper un besoin de capacité, à la consommation électrique pour organiser la production et aux ventes pour planifier le réapprovisionnement. Chaque application nécessite son propre horizon et une référence adaptée.

## 2. Du RNN au LSTM

Un réseau récurrent simple actualise un état caché à chaque pas. Lors de la rétropropagation, des multiplications successives peuvent atténuer fortement le gradient et compliquer l’apprentissage des dépendances lointaines. Le LSTM ajoute une mémoire et apprend à en contrôler l’accès.

Pour une entrée x et l’état caché précédent h, les portes sont calculées à partir de leur concaténation. La sigmoïde donne un coefficient entre 0 et 1 par dimension.

- La porte d’oubli f dose la mémoire conservée.
- La porte d’entrée i contrôle l’ajout du contenu candidat g, calculé avec tanh.
- La mémoire devient c(t) = f ⊙ c(t−1) + i ⊙ g.
- La porte de sortie o produit h(t) = o ⊙ tanh(c(t)).

Le symbole ⊙ indique un produit élément par élément. Le chemin additif facilite la circulation du gradient. Ce mécanisme ne garantit aucun gain sur un RNN simple. L’expérience compare le LSTM à la persistance.

## 3. Données et protocole

[Jeu demandé sur Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate) · [Archive Jena Climate utilisée, miroir TensorFlow](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip).

Le CSV contient 420 551 lignes au pas nominal de dix minutes. On conserve la première occurrence de chaque horodatage (327 répétitions), trie les dates et garde les mesures à l’heure pile de 2009 à 2016. L’horizon choisi correspond au prochain point horaire. Les moyennes journalières servent uniquement à la figure.

La réindexation horaire matérialise les trous. Le code remplace −9999 par une valeur manquante et écarte les fenêtres incomplètes sans interpolation. Chaque séquence utilise 13 observations horaires pour calculer 12 pas de 11 variables.

- Température, humidité relative, pression et vitesse du vent.
- Variations horaires des trois premières mesures.
- Sinus et cosinus de l’heure et du jour de l’année pour représenter les cycles sans rupture à minuit.

Les moyennes et écarts-types sont estimés sur 2009–2014 uniquement. Une fenêtre peut utiliser les heures précédant le début d’une année. La date de la cible détermine son groupe.

| Cibles | Séquences | Usage |
|---|---:|---|
| 2009–2014 | 52 514 | Ajuster les poids |
| 2015 | 8 746 | Choisir l’époque de plus faible MAE |
| 2016 | 8 697 | Évaluer le modèle retenu |

## 4. Apprentissage et limites

Le LSTM comporte une couche de 32 unités. Une projection linéaire du dernier état prédit la variation de température. On ajoute cette variation à la dernière observation. Une variation nulle reproduit exactement la persistance.

Adam, taux 0,003, lots de 256, perte Smooth L1 avec seuil de 0,5 °C. Graine PyTorch 42. Les fenêtres d’entraînement sont mélangées en conservant leur ordre interne. Sur les 30 époques maximales, l’arrêt après cinq époques sans progrès intervient à la 20ᵉ. La 15ᵉ est retenue avec une MAE de validation de 0,445 °C.

Le tableau de bord juxtapose des prévisions à une heure, chacune actualisée avec les observations réelles. Une vue de trois jours ne mesure donc pas une prévision à 72 heures. Le résultat porte sur une station et une année de test. Les périodes manquantes sont exclues. Pour étudier la robustesse, on pourrait répéter la validation sur plusieurs années et comparer à une régression linéaire utilisant les mêmes variables.

## Repères bibliographiques

- Hochreiter et Schmidhuber (1997), [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735).
- Gers, Schmidhuber et Cummins (2000), [Learning to Forget](https://doi.org/10.1162/089976600300015015).
