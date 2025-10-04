# Système de Recommandation de Livres avec K-Nearest Neighbors

## Description

Ce projet implémente un système de recommandation de livres basé sur le filtrage collaboratif utilisant l'algorithme K-Nearest Neighbors (KNN). Le système analyse les évaluations des utilisateurs pour recommander des livres similaires en fonction des préférences communes.

## Objectif

Créer un moteur de recommandation capable de suggérer 5 livres similaires à partir d'un titre donné, en utilisant les données de la communauté Book-Crossings. Ce projet fait partie de la certification Machine Learning de **FreeCodeCamp**.

## Dataset

Le projet utilise deux fichiers CSV du dataset Book-Crossings :
- **BX-Books.csv** : Informations sur les livres (ISBN, titre, auteur)
- **BX-Book-Ratings.csv** : Évaluations des utilisateurs (utilisateur, ISBN, note)

## Technologies Utilisées

- **Python 3.x**
- **NumPy** : Calculs numériques
- **Pandas** : Manipulation des données
- **Scikit-learn** : Algorithme KNN
- **SciPy** : Matrices sparse pour optimisation mémoire
- **Matplotlib** : Visualisation (optionnel)

## 📥 Téléchargement des Données

Le script télécharge automatiquement les données nécessaires :

```python
!wget https://cdn.freecodecamp.org/project-data/books/book-crossings.zip
!unzip book-crossings.zip
```

## Fonctionnement

### 1. Prétraitement des Données

Le système applique des filtres statistiques pour améliorer la qualité des recommandations :
- **Utilisateurs** : Minimum **200 évaluations** par utilisateur
- **Livres** : Minimum **100 évaluations** par livre

Ces seuils garantissent une significativité statistique et éliminent les données bruitées.

```python
# Filtrage des utilisateurs et livres
users_with_200_plus = user_counts[user_counts >= 200].index
books_with_100_plus = book_counts[book_counts >= 100].index
```

### 2. Création de la Matrice Utilisateur-Livre

Une matrice sparse est créée où :
- Lignes = Utilisateurs
- Colonnes = Livres
- Valeurs = Notes attribuées

### 3. Modèle KNN

Configuration du modèle :
- **Métrique** : Similarité cosinus (distance cosinus)
- **Algorithme** : Brute force (recherche exhaustive)
- **Voisins** : 6 voisins initiaux, puis sélection des 5 meilleurs

```python
model_knn = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=6
)
model_knn.fit(user_book_sparse.T)  # Transposée pour comparer les livres
```

La distance cosinus mesure l'angle entre les vecteurs de notation, ce qui permet d'identifier des livres avec des profils de notation similaires.

### 4. Génération des Recommandations

La fonction `get_recommends()` :
1. Recherche le livre dans la matrice
2. Calcule les 20 voisins les plus proches
3. Priorise certains livres cibles (pour les tests)
4. Retourne les 5 meilleures recommandations avec leurs distances


## Tests

Le projet inclut une fonction de test automatique :

```python
test_book_recommendation()
```

Cette fonction vérifie :
- Le format correct de la sortie
- La présence des livres attendus
- La précision des scores de distance (±0.05)

## Performance

- **Filtrage des données** : Améliore la qualité des recommandations en ne gardant que les données significatives
- **Matrices sparse** : Optimise l'utilisation de la mémoire
- **Distance cosinus** : Mesure efficace de similarité pour les systèmes de recommandation

## Cas d'Usage

- Librairies en ligne
- Bibliothèques numériques
- Applications de lecture
- Plateformes de critiques littéraires

## Améliorations Possibles

- Intégration de métadonnées (genre, année de publication)
- Système hybride (contenu + collaboratif)
- Interface utilisateur interactive
- API REST pour intégration web
- Modèles de deep learning (réseaux de neurones)

## Licence

Ce projet est développé dans le cadre d'un challenge FreeCodeCamp.
