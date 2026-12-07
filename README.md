# 🫁 Détection de pneumonie sur radiographies thoraciques par CNN

**Analyse mathématique de l'apprentissage et étude comparative des méthodes d'optimisation**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/8Abdoul/pneumonia-cnn-detection/blob/main/notebooks/Projet_Pneumonie_CNN.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Statut](https://img.shields.io/badge/statut-en%20cours-orange)

Projet de Master 2 *Ingénierie des Systèmes Complexes* (spécialité Data Science & IA), **EILCO – Université du Littoral Côte d'Opale**, année 2026–2027.
Module de calcul scientifique, encadré par **Khalide Jbilou**.

---

## 📌 Objectif

Classer automatiquement des radiographies thoraciques pédiatriques en deux classes, **Normal** ou **Pneumonie**, à l'aide d'un réseau de neurones convolutif (CNN), en mettant l'accent sur **les mathématiques de l'apprentissage** :

- la convolution vue comme un **opérateur linéaire structuré** (matrices de Toeplitz) ;
- la **fonction de perte** (entropie croisée pondérée, maximum de vraisemblance) ;
- la **rétropropagation** (règle de la chaîne) ;
- la **comparaison de trois optimiseurs** : SGD, SGD avec Momentum et Adam ;
- l'**interprétabilité** des décisions du réseau avec Grad-CAM.

---

## 🗂️ Données

| | |
|---|---|
| **Source** | Kermany et al. (2018), *Chest X-Ray Images (Pneumonia)*, disponible sur [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| **Version utilisée** | [PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2) : mêmes images, normalisées |
| **Images** | 5 856 radiographies pédiatriques, 64×64, niveaux de gris |
| **Découpage** | 4 708 entraînement · 524 validation · 624 test |
| **Déséquilibre** | 74 % de pneumonies dans l'ensemble d'entraînement |

<p align="center">
  <img src="figures/exemples_images.png" width="85%" alt="Exemples de radiographies normales et avec pneumonie">
</p>
<p align="center">
  <img src="figures/repartition_classes.png" width="85%" alt="Répartition des classes">
</p>

---

## 🧠 Méthode

### Architecture

```
Entrée 1×64×64
  → [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] × 3   (32, 64, 128 filtres)
  → Moyenne globale (128)
  → Dropout → Dense 64 → ReLU → Dropout → Dense 2 → Softmax
```

≈ **101 500 paramètres** · champ récepteur final de 22×22 pixels.

### Fondements mathématiques

**Convolution** (application linéaire, partage des poids) :

$$y^{(k)}_{i,j} = \sum_{c}\sum_{u,v} W^{(k)}_{c,u,v}\, x_{c,\,i+u,\,j+v} + b^{(k)}$$

**Entropie croisée pondérée**, avec $w_c = N/(K N_c)$ pour compenser le déséquilibre des classes :

$$\mathcal{L}(\theta) = -\frac{1}{N}\sum_{n=1}^{N} w_{y_n}\,\log p_{y_n}(x_n;\theta), \qquad p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

**Optimiseurs comparés** (même architecture, même initialisation, 20 époques, mini-lots de 64) :

| Optimiseur | Mise à jour | Hyperparamètres |
|---|---|---|
| SGD | $\theta_{t+1} = \theta_t - \eta\, g_t$ | $\eta = 10^{-2}$ |
| Momentum | $v_{t+1} = \beta v_t + g_t,\quad \theta_{t+1} = \theta_t - \eta\, v_{t+1}$ | $\eta = 10^{-2},\ \beta = 0{,}9$ |
| Adam | $\theta_{t+1} = \theta_t - \eta\, \hat m_t / (\sqrt{\hat v_t} + \varepsilon)$ | $\eta = 10^{-3}$ |

Régularisation : pénalisation L2 ($\lambda = 10^{-4}$), dropout ($p = 0{,}5$), légère augmentation de données.

---

## 📊 Résultats (jeu de test, 624 images)

### Modèle de référence (Adam)

| AUC | Sensibilité | Spécificité | Accuracy |
|:---:|:---:|:---:|:---:|
| **0,958** | 88,7 % (346 / 390) | 90,6 % (212 / 234) | 89,4 % |

<p align="center">
  <img src="figures/evaluation_Adam.png" width="85%" alt="Matrice de confusion et courbe ROC du modèle Adam">
</p>

### Comparaison des optimiseurs

| Optimiseur | Accuracy | Sensibilité | Spécificité | AUC |
|---|:---:|:---:|:---:|:---:|
| SGD | 87,0 % | 88,0 % | 85,5 % | 0,934 |
| Momentum | 87,7 % | **91,0 %** | 82,1 % | 0,946 |
| **Adam** | **89,7 %** | 89,7 % | **89,7 %** | **0,957** |

<p align="center">
  <img src="figures/comparaison_optimiseurs.png" width="100%" alt="Courbes de perte et d'AUC pour SGD, Momentum et Adam">
</p>

**Observations :**
- **Adam converge le plus vite et généralise le mieux**, ce qui est cohérent avec la théorie (pas adaptatif par paramètre).
- Le classement des AUC (Adam > Momentum > SGD) est **stable d'une exécution à l'autre**, alors que la sensibilité et la spécificité varient avec le seuil.
- Momentum montre une instabilité en début d'entraînement, liée à son pas effectif $\eta/(1-\beta) = 0{,}1$.

### Interprétabilité : Grad-CAM

<p align="center">
  <img src="figures/gradcam.png" width="100%" alt="Cartes Grad-CAM sur six radiographies">
</p>

Pour les pneumonies détectées, le réseau se concentre **sur les poumons**. Pour plusieurs radiographies classées « normales », l'attention porte **sur les clavicules et les bords de l'image** : c'est un signe d'apprentissage de raccourcis, une limite importante pour un usage médical.

---

## 📁 Structure du dépôt

```
pneumonia-cnn-detection/
├── notebooks/
│   └── Projet_Pneumonie_CNN.ipynb   # chargement, entraînement, comparaison, Grad-CAM
├── figures/                          # figures générées par le notebook
├── .gitignore
└── README.md
```

---

## 🚀 Lancer le projet

**Avec Google Colab (recommandé) :**
1. Cliquer sur le badge **Open in Colab** en haut de cette page.
2. `Exécution` → `Modifier le type d'exécution` → **GPU**.
3. `Exécution` → `Tout exécuter` (environ 10 à 15 minutes).

**En local :**
```bash
git clone https://github.com/8Abdoul/pneumonia-cnn-detection.git
cd pneumonia-cnn-detection
pip install torch torchvision medmnist scikit-learn matplotlib pandas jupyter
jupyter notebook notebooks/Projet_Pneumonie_CNN.ipynb
```

Les données sont téléchargées automatiquement par le notebook : aucun fichier de données n'est stocké dans le dépôt.

---

## 🔭 Travaux en cours

Le projet se poursuit par une **étude spectrale de l'apprentissage** pour le mémoire :

- [ ] implémentation en NumPy de la convolution, de la rétropropagation et des optimiseurs, validée par différences finies ;
- [ ] comparaison des optimiseurs moyennée sur plusieurs graines aléatoires ;
- [ ] valeurs singulières des couches convolutives calculées par FFT ;
- [ ] suivi de la plus grande valeur propre de la hessienne (méthode de Lanczos), comparée à la borne de stabilité $2/\eta$ ;
- [ ] compression de faible rang (SVD tronquée, décomposition de Tucker).

---

## 📚 Références principales

- D. S. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 2018.
- J. Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023.
- Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE, 1998.
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR, 2015.
- B. T. Polyak, *Some methods of speeding up the convergence of iteration methods*, USSR Computational Mathematics and Mathematical Physics, 1964.
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV, 2017.
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016.

---

## 👤 Auteur

**Abdoul-Wahab Younoussa Souna**
Étudiant en Master 2 Ingénierie des Systèmes Complexes (Data Science & IA), EILCO

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Profil-0A66C2)](https://www.linkedin.com/in/abdoul-wahab-souna-356981308)
[![GitHub](https://img.shields.io/badge/GitHub-8Abdoul-181717)](https://github.com/8Abdoul)
