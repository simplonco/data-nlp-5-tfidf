---
title: "NLP 5 : TfIdf"
description: "Transforme des textes en features numériques avec le TF-IDF (TfidfVectorizer) de scikit-learn et compare-le au Bag of Words."
show_toc: true
---

Continue ton voyage dans le monde du Natural Language Processing (NLP) en explorant le **sentiment analysis** !

## Objectifs

- Connaître le principe du _sentiment analysis_
- Comprendre la notion de _TfIdf_
- Réaliser un _TfIdf_ grâce à scikit-learn

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "NLP 4 : Bag of Words"](https://simplonco.github.io/data-nlp-4-bag-of-words/)

## TF-IDF

TF-IDF signifie **term frequency–inverse document frequency**. C'est assez proche du Bag of Words, avec un calcul supplémentaire qui améliore souvent les résultats. Le TF-IDF compte le nombre d'occurrences d'un mot dans une phrase, puis le compare au nombre d'occurrences dans le corpus de texte en entier.

Un mot très présent dans l'ensemble du dataset, et très présent également dans notre phrase n'aura sans doute qu'un faible impact sur la classification. Par exemple, dans un algorithme anti-spam, le fait que le verbe `avoir` soit présents dans les spams et dans les non-spams ne va pas m'aider à les filtrer. Le TF-IDF calcule donc un ratio qui donne plus d'importance aux mots présents dans une phrase et pas spécialement dans tout le dataset. Cela permet indirectement de filtrer les stopwords, mais n'empêche pas un nettoyage préalable.

| Index | Sentence |
| ----- | -------- |
| 0 | It is good |
| 1 | It is not good |
| 2 | It is very good |
| 3 | It is bad |

Le résultat du TF-IDF sera le suivant. Le mot `it`, qui est présent dans toutes les phrases, aura une importance plus faible que `not` ou `very`, qui sont présents dans une seule phrase.

|  | bad | good | is | it | not | very |
| --- | --- | ---- | --- | --- | --- | ---- |
| 0 | 0.0 | 0.65 | 0.53 | 0.53 | 0.00 | 0.00 |
| 1 | 0.0 | 0.46 | 0.37 | 0.37 | 0.72 | 0.00 |
| 2 | 0.0 | 0.46 | 0.37 | 0.37 | 0.00 | 0.72 |
| 3 | 0.8 | 0.00 | 0.42 | 0.42 | 0.00 | 0.00 |

**La syntaxe**  
La syntaxe est très proche de `CountVectorizer` :

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Le dataset de phrases présenté plus haut
df = pd.DataFrame({'sentence': ["It is good", "It is not good", "It is very good", "It is bad"]})

tfidf = TfidfVectorizer()
tfidf.fit(df['sentence'])
```

**Paramètres du TF-IDF**

Les paramètres sont globalement les mêmes : `lowercase`, `stop_words`, `ngram_range`, `max_features`.

**Documentation officielle avec exemples** : [https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)  
**ESSENTIEL - Machine Learning TV - Feature Extraction from Text** : explication vidéo du modèle TF-IDF (de 6 minutes 48 à 11 minutes 33). [https://www.youtube.com/watch?v=7YacOe4XwhY&list=PLIG2x2RJ_4LTF-IIu7-J3y_yg8LRe1WZq&index=3](https://www.youtube.com/watch?v=7YacOe4XwhY&list=PLIG2x2RJ_4LTF-IIu7-J3y_yg8LRe1WZq&index=3)
{:.alert-info}

## Challenge - Tweetons !

Nous allons effectuer les mêmes missions que dans la ressource précédente, afin de comparer les deux méthodes (TfIdf Vectorizer et CountVectorizer). Pour rappel, les missions étaient les suivantes :

1. Importe [cet ensemble de données](https://github.com/murpi/wilddata/raw/master/quests/tweets.zip) de tweets dans un DataFrame.
2. Ne garde que les tweets positifs et négatifs (tu excluras donc les `neutral`). Quel est le pourcentage de tweets positifs/négatifs ?
3. Copie la colonne `text` dans une **Série** `X`, et la colonne `sentiment` dans une **Série** `y`. Applique un train test split avec le `random_state = 32`.
4. Crée un modèle `vectorizer` avec scikit-learn en utilisant la méthode `TfidfVectorizer`.  Entraîne ton modèle sur `X_train`, puis crée une matrice de *features* `X_train_CV`. Crée la matrice `X_test_CV` sans ré-entraîner le modèle. Le format de la matrice `X_test_CV` doit être `4091x15806` avec `44633 stored elements`.
5. Entraîne maintenant une régression logistique avec les paramètres par défaut. Tu devrais obtenir les résultats suivants : `0.931` pour le jeu d'entraînement, et `0.873` pour le jeu de test.

### Critères de réussite

- *TfidfVectorizer* est utilisée pour le preprocessing
- La classification de tweets est faite grâce à un algorithme de régression logistique.
- La performance de l'algorithme de régression logistique est mesurée.
- Toutes les étapes sont réalisées.

---

[Voir la solution](solution){:.alert-info}
