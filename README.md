#  Détection de Visage Réel ou Falsifié
> Projet de Vision par Ordinateur — Master Informatique Visuelle, USTHB  
> Dataset : **CelebA-Spoof** (Face Anti-Spoofing)

---

##  Description

Ce projet implémente et compare trois approches de classification **Réel / Faux** sur des visages :

1. **ACP Manuelle** — Réduction de dimensionnalité par analyse en composantes principales (implémentation from-scratch avec NumPy)
2. **KNN** — K-Nearest Neighbors sur les composantes principales
3. **SVM** — Support Vector Machine (noyau RBF) sur les composantes principales
4. **Modèle Hybride ACP+CNN** — Fusion tardive d'une branche CNN (images RGB 128×128) et d'une branche ACP (features projetées), entraîné avec Keras/TensorFlow

---

##  Résultats

| Modèle | Accuracy | AUC |
|--------|:--------:|:---:|
| KNN (ACP) | — | — |
| SVM (ACP) | — | — |
| **ACP+CNN Hybride** | **meilleur** | **~0.9896** |

> Le modèle hybride surpasse les approches classiques grâce à la fusion des features visuelles profondes (CNN) et des composantes statistiques (ACP).

---

##  Structure du projet

```
Detection de visage réel ou falsifié/
│
├── La_derniere_version.ipynb   # Notebook principal (version finale complète)
├── test.ipynb                  # Notebook de tests intermédiaires
├── final.ipynb                 # Version antérieure
├── Rapport_AD.pdf              # Rapport académique
└── README.md
```

---

##  Pipeline

### 1. ACP Manuelle (NumPy)
- Calcul de l'individu moyen
- Centrage et réduction
- Matrice de corrélation R
- Décomposition en valeurs propres (eigenvectors)
- Scree plot + inertie cumulée (seuils 80% / 90% / 95%)
- Sélection du k optimal via accuracy SVM + inertie ≥ 90%
- Tableaux cos², contributions des variables

### 2. Classification Classique
- **KNN** sur les projections ACP
- **SVM RBF** avec `class_weight='balanced'`, StandardScaler, probabilités calibrées
- Courbes ROC, matrices de confusion, rapports de classification

### 3. Modèle Hybride ACP+CNN
- **Branche CNN** : Conv2D × 3 blocs (32→64→128 filtres) + BatchNorm + Dropout + GlobalAveragePooling
- **Branche ACP** : Dense 64 → LayerNorm → Dense 32
- **Fusion** : Concatenate → Dense 128 → BN → Dropout → Dense 64 → Sigmoid
- Optimiseur Adam (lr=1e-4, clipnorm=1.0), EarlyStopping (patience=7), ReduceLROnPlateau
- `class_weight='balanced'` pour gérer le déséquilibre de classes

---

##  Dépendances

```bash
pip install numpy pandas matplotlib seaborn opencv-python scikit-learn tensorflow
```

| Bibliothèque | Usage |
|---|---|
| `numpy` | ACP manuelle, calculs matriciels |
| `opencv-python` | Chargement et redimensionnement images |
| `scikit-learn` | KNN, SVM, métriques, PCA sklearn |
| `tensorflow / keras` | Modèle hybride CNN |
| `matplotlib / seaborn` | Visualisations |

---

##  Exécution

Le notebook est conçu pour **Kaggle** avec le dataset CelebA-Spoof :

```
/kaggle/input/datasets/attentionlayer241/celeba-spoof-for-face-antispoofing/
└── CelebA_Spoof_/CelebA_Spoof/Data/
    ├── train/
    └── test/
```

Pour l'exécuter localement, modifier `BASE_PATH` dans la cellule de configuration :

```python
BASE_PATH = Path("/chemin/local/vers/CelebA_Spoof")
```

---

##  Fichiers générés

Après exécution, les fichiers suivants sont produits dans `/kaggle/working/` :

| Fichier | Description |
|---|---|
| `acp_etapes1_4.png` | Visualisation des 4 étapes ACP |
| `scree_plot.png` | Éboulis des valeurs propres + inertie cumulée |
| `acp_reconstruction.png` | Reconstruction image selon k composantes |
| `choix_k.png` | Accuracy vs k, Inertie vs k |
| `hybrid_history.png` | Courbes d'entraînement (Accuracy / Loss / AUC) |
| `hybrid_confusion.png` | Matrice de confusion du modèle hybride |
| `hybrid_roc.png` | Courbe ROC du modèle hybride |
| `test_images_predictions.png` | Prédictions visuelles sur 20 images test |
| `best_hybrid.h5` | Checkpoint du meilleur modèle |
| `hybrid_final.h5` | Modèle final sauvegardé |

--

Projet réalisé dans le cadre du module **Informatique Visuelle**  
Master Informatique Visuelle — USTHB
