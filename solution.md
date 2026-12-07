---
title: "NLP 5 : TfIdf - Solution"
description: "Transforme des textes en features numériques avec le TF-IDF (TfidfVectorizer) de scikit-learn et compare-le au Bag of Words."
show_toc: true
parent: "NLP 5 : TfIdf"
---

Voici une solution au challenge. Ce n'est pas la seule possible, mais elle fonctionne !

## 1. Importer les tweets

```python
import pandas as pd

df = pd.read_csv("https://github.com/murpi/wilddata/raw/master/quests/tweets.zip")
print(df.shape)
# (27480, 4)
```

## 2. Garder les tweets positifs et négatifs

```python
df = df[df['sentiment'] != 'neutral']
print(df['sentiment'].value_counts(normalize=True))
```

Sortie :

```text
sentiment
positive    0.524476
negative    0.475524
Name: proportion, dtype: float64
```

Comme dans la ressource précédente : 52,4 % de tweets positifs et 47,6 % de tweets négatifs.

## 3. Train test split

L'énoncé ne précise pas de `train_size`. Par défaut, `train_test_split` garde 75 % des lignes pour l'entraînement : avec le même `random_state`, le découpage est donc identique à celui de la ressource précédente.

```python
from sklearn.model_selection import train_test_split

X = df['text']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=32)
print(X_train.shape, X_test.shape)
# (12272,) (4091,)
```

## 4. TfidfVectorizer

Le `fit` se fait uniquement sur `X_train`. Si tu refais un `fit` sur `X_test`, la liste de mots change : la matrice de test n'a plus les mêmes colonnes que celle d'entraînement, et le modèle ne peut plus s'en servir.
{:.alert-warning}

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
vectorizer.fit(X_train)

X_train_CV = vectorizer.transform(X_train)
X_test_CV = vectorizer.transform(X_test)

print(repr(X_test_CV))
# <Compressed Sparse Row sparse matrix of dtype 'float64'
# 	with 44633 stored elements and shape (4091, 15806)>
```

La matrice a exactement le même format qu'avec `CountVectorizer` : les mots et leurs positions sont les mêmes. Seules les valeurs changent : ce ne sont plus des nombres entiers d'occurrences (`int64`), mais des poids décimaux (`float64`).

## 5. Régression logistique

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train_CV, y_train)

print(round(model.score(X_train_CV, y_train), 3))
# 0.931
print(round(model.score(X_test_CV, y_test), 3))
# 0.873
```

## Comparaison avec CountVectorizer

| Vectorizer | Score sur le jeu d'entraînement | Score sur le jeu de test |
| --- | --- | --- |
| `CountVectorizer` | 0.966 | 0.877 |
| `TfidfVectorizer` | 0.931 | 0.873 |

Sur ces tweets, avec les paramètres par défaut, les deux méthodes donnent presque le même score sur le jeu de test. Le TF-IDF n'est donc pas toujours meilleur que le Bag of Words. En revanche, l'écart entre le jeu d'entraînement et le jeu de test est plus faible avec le TF-IDF : le modèle fait moins d'overfitting.
