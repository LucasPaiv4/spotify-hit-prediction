# Spotify Hit Prediction

A machine learning project that predicts whether a song will be a **hit** from its
Spotify audio features, comparing two classification algorithms — Decision Tree
and K-Nearest Neighbors (KNN). The work covers the full pipeline, from data
cleaning to a critical evaluation of the results.

**Author:** Lucas Paiva de Araújo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LucasPaiv4/spotify-hit-prediction/blob/main/spotify_hit_prediction.ipynb)

## The problem

The goal is to predict whether a track is a **hit** — defined as a Spotify
popularity score of 70 or higher — from audio features such as danceability,
energy, loudness, valence, and tempo. It is a binary classification task with a
strong class imbalance (only about 4.7% of the tracks are hits).

The dataset is a public Spotify tracks set, loaded directly from a URL inside the
notebook (no manual download required).

## Analysis pipeline

1. **Exploratory analysis** — attribute types, missing values, duplicates, target
   distribution, and feature/popularity correlations.
2. **Preprocessing** — dropping identifier columns; median imputation for numeric
   features and mode for categorical; duplicate removal; conservative outlier
   filtering via the IQR rule (3×IQR); range-consistency checks for normalized
   features; and label encoding.
3. **Modeling setup** — standardization (required by KNN, which is
   scale-sensitive), a stratified train/test split, and 10-fold stratified
   cross-validation.
4. **Decision Tree** — tuned over two hyperparameters (`max_depth`,
   `min_samples_split`) via `GridSearchCV`, evaluated with accuracy, F1,
   precision, recall, a confusion matrix, and feature importance.
5. **KNN** — tuned over two hyperparameters (`n_neighbors`, `metric`).
6. **Comparison and cross-validation** — side-by-side metrics and 10-fold CV.
7. **Class balancing with SMOTE** — oversampling applied to the training set
   only (and inside the CV pipeline to avoid leakage), to address the imbalance.
8. **Discussion and conclusion**.

## Key findings

- The baseline models reached ~94% accuracy but barely detected hits
  (hit-class F1 ≈ 0.05). Given that only ~4.7% of tracks are hits, this accuracy
  is misleading — always predicting "non-hit" would already score ~95%.
- **Applying SMOTE to the training set substantially improved minority-class
  detection.** The Decision Tree's recall on the hit class rose to ~0.53 (it now
  catches over half of the real hits) and KNN's to ~0.32, with hit-class F1
  roughly doubling. The expected trade-off was lower overall accuracy (down to
  0.66 and 0.79, respectively).
- Hit-class precision stayed low (~0.07–0.08), revealing a deeper limitation:
  audio features alone do not cleanly separate hits from non-hits. Balancing
  corrects the model's bias but cannot create signal the features lack.
- The most influential features matched the popularity correlations — `loudness`,
  `energy`, and `danceability` — consistent with commercially popular tracks.
- **Next steps:** threshold tuning, adding contextual variables (artist
  popularity, release timing), and trying Random Forest and SVM.

## How to run

The easiest way is to open it in Google Colab via the badge above. To run
locally:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook spotify_hit_prediction.ipynb
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter
