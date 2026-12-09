# Reconnaissance de Gestes de la Main en Temps Réel (Vision par Ordinateur)

> **Projet Académique — EMSI Centre (5IAD — Groupe 3)**  
> **Sujet 1 :** *Hand Gesture Recognition (Image / Vidéo)* — Architecture CPU légère en 4 phases  
> **Réalisé par :** **Mohammed Amine Elkhaldy** & **Elheimer Ayman**

---

## 1. Architecture du Pipeline (4 Phases)

1. **Phase 1 — Prétraitement (`src/phase1_preprocessing.py`) :** Redimensionnement uniforme (640×480), conversion en niveaux de gris et égalisation adaptative d'histogramme (CLAHE).
2. **Phase 2 — Extraction de Caractéristiques (`src/phase2_feature_extraction.py`) :** Détection des **21 points clés (landmarks 3D)** via **MediaPipe Hands** sur CPU + normalisation géométrique (vecteur de 63 dimensions).
3. **Phase 3 — Apprentissage / Entraînement (`src/phase3_training.py`) :** Entraînement et comparaison **SVM (noyau RBF)** vs **Random Forest** sous Scikit-Learn (validation croisée 5-Fold + matrice de confusion).
4. **Phase 4 — Reconnaissance / Inférence (`src/phase4_inference.py`) :** Prédiction sur image, lot d'images ou webcam temps réel avec squelette annoté, score de confiance et latence CPU (ms/FPS).

**Classes reconnues :** `poing`, `paume`, `victoire`, `pouce_leve`, `ok`.

---

## 2. Commandes d'Exécution

    source venv/bin/activate
    python -m src.pipeline --mode train
    python -m src.pipeline --mode image --input data/samples
    python -m src.pipeline --mode webcam
    python -m unittest discover -s tests -v

---

## 3. Répartition des Tâches du Binôme (EMSI Centre — 5IAD — Groupe 3)

| Membre du Binôme | Responsabilités Techniques & Livrables |
| :--- | :--- |
| **Mohammed Amine Elkhaldy** | Architecture du pipeline 4 phases, dépôt GitHub, **Phase 1** (`phase1_preprocessing.py`) & **Phase 2** (`phase2_feature_extraction.py` — MediaPipe 21 landmarks). |
| **Elheimer Ayman** | **Phase 3** (`phase3_training.py` — benchmark SVM vs Random Forest & graphiques), **Phase 4** (`phase4_inference.py`) & batterie de tests finaux (`tests/test_final_pipeline.py`). |
