# Prédiction des Coûts de Santé avec Régression

## Description

Ce projet utilise un réseau de neurones profond (Deep Neural Network) pour prédire les coûts d'assurance santé des patients en fonction de leurs caractéristiques démographiques et de style de vie. Le modèle est construit avec TensorFlow/Keras et fait partie de la certification Machine Learning de **FreeCodeCamp**.

## Objectif

Développer un modèle de régression capable de prédire avec précision les frais médicaux d'assurance, avec un objectif de **Mean Absolute Error (MAE) inférieur à 3500$**.

## Dataset

Le dataset `insurance.csv` contient **1338 observations** avec les variables suivantes :

### Variables d'entrée (Features)
- **age** : Âge du bénéficiaire
- **sex** : Sexe (male/female)
- **bmi** : Indice de masse corporelle
- **children** : Nombre d'enfants à charge
- **smoker** : Statut fumeur (yes/no)
- **region** : Région de résidence (northeast, northwest, southeast, southwest)

### Variable cible (Target)
- **expenses** : Coûts médicaux facturés par l'assurance

## Technologies Utilisées

- **Python 3.x**
- **TensorFlow 2.x / Keras** : Construction et entraînement du modèle
- **Pandas** : Manipulation des données
- **NumPy** : Calculs numériques
- **Matplotlib** : Visualisation des résultats
- **Scikit-learn** : Normalisation des données
- **TensorFlow Docs** : Utilitaires pour la visualisation


## Téléchargement des Données

```bash
wget https://cdn.freecodecamp.org/project-data/health-costs/insurance.csv
```

## Méthodologie

### 1. Exploration des Données

Analyse initiale du dataset :
- Vérification de la forme et des types de données
- Identification des valeurs manquantes
- Statistiques descriptives

### 2. Prétraitement des Données

#### Encodage des Variables Catégorielles

**Label Encoding** pour les variables binaires 

#### Division Train/Test

- **80%** des données pour l'entraînement
- **20%** des données pour le test

#### Normalisation

Utilisation de **StandardScaler** pour standardiser les features

Cette étape améliore la convergence du modèle en mettant toutes les variables sur la même échelle.

### 3. Architecture du Modèle

Réseau de neurones séquentiel avec 4 couches.

**Caractéristiques :**
- **Couche 1** : 128 neurones + ReLU + Dropout (20%)
- **Couche 2** : 64 neurones + ReLU + Dropout (20%)
- **Couche 3** : 32 neurones + ReLU
- **Couche 4** : 1 neurone (prédiction continue)

**Fonction de perte** : Mean Squared Error (MSE)
**Optimiseur** : Adam (learning_rate=0.001)
**Métriques** : MAE, MSE

### 5. Entraînement

## Évaluation des Performances

### Métriques Utilisées

- **MAE (Mean Absolute Error)** : Erreur absolue moyenne en dollars
- **MSE (Mean Square Error)** : Erreur quadratique moyenne
- **Loss** : Fonction de perte globale

### Critère de Réussite

**MAE < 3500$** sur le dataset de test

## Résultats Attendus

Le modèle devrait atteindre :
- **MAE** : < 3500$
- **Corrélation** : Forte entre prédictions et valeurs réelles
- **Généralisation** : Bonnes performances sur données non vues

## Points Clés du Projet

1. **Preprocessing robuste** : Encodage adapté selon le type de variable
2. **Normalisation** : Essentielle pour la convergence du réseau
3. **Régularisation** : Dropout pour éviter le surapprentissage
4. **Callbacks intelligents** : Early stopping et LR reduction
5. **Validation croisée** : 20% des données train pour validation

## Cas d'Usage

- Compagnies d'assurance santé
- Évaluation des risques médicaux
- Planification budgétaire en santé publique
- Analyse prédictive des coûts hospitaliers

## Améliorations Possibles

- **Feature Engineering** : Créer des variables d'interaction (ex: age × smoker)
- **Modèles Ensemble** : Combiner plusieurs modèles (Random Forest, XGBoost)
- **Hyperparameter Tuning** : Optimisation avec Grid Search ou Bayesian Optimization
- **Régularisation L1/L2** : Ajouter de la régularisation dans les couches
- **Architecture plus profonde** : Tester avec plus de couches
- **Cross-validation K-Fold** : Validation plus robuste

## Tests

Le notebook inclut une cellule de test automatique qui :
1. Évalue le modèle sur les données de test
2. Calcule le MAE
3. Affiche le message de réussite si MAE < 3500$

## Licence

Ce projet est développé dans le cadre d'un challenge FreeCodeCamp.