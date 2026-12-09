import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.phase1_preprocessing import FramePreprocessor
from src.phase2_feature_extraction import HandFeatureExtractor

GESTURE_CLASSES: List[str] = ["poing", "paume", "victoire", "pouce_leve", "ok"]


def _rotate_2d(pts: np.ndarray, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return pts @ rot.T


def _augment_feature_vector(
    vec42: np.ndarray, rng: np.random.Generator, n_aug: int = 20
) -> List[np.ndarray]:
    """Génère des variations réalistes (rotation légère, bruit capteur, miroir) d'un vecteur 42D."""
    base_pts = vec42.reshape(21, 2).astype(np.float32)
    augmented: List[np.ndarray] = []
    for _ in range(n_aug):
        pts = base_pts.copy()
        if rng.random() < 0.35:
            pts[:, 0] = -pts[:, 0]
        pts = _rotate_2d(pts, rng.uniform(-0.22, 0.22))
        pts += rng.normal(0.0, 0.015, size=pts.shape).astype(np.float32)
        augmented.append(HandFeatureExtractor.normalize_landmarks(pts))
    return augmented


def _generate_anatomical_hand(gesture: str, rng: np.random.Generator) -> np.ndarray:
    pts = np.zeros((21, 2), dtype=np.float32)
    w_scale = rng.uniform(0.85, 1.15)
    h_scale = rng.uniform(0.85, 1.15)

    pts[0] = [0.0, 0.0]
    pts[1] = [-0.14 * w_scale, -0.07 * h_scale]
    pts[5] = [-0.12 * w_scale, -0.36 * h_scale]
    pts[9] = [-0.03 * w_scale, -0.39 * h_scale]
    pts[13] = [0.05 * w_scale, -0.37 * h_scale]
    pts[17] = [0.13 * w_scale, -0.33 * h_scale]

    if gesture == "paume":
        pts[2] = [-0.23 * w_scale, -0.17 * h_scale]
        pts[3] = [-0.30 * w_scale, -0.27 * h_scale]
        pts[4] = [-0.36 * w_scale, -0.36 * h_scale]
        specs = [(5, -0.05, 0.36), (9, 0.00, 0.41), (13, 0.04, 0.38), (17, 0.08, 0.31)]
        for mcp, sp_x, length in specs:
            seg = (length / 3.0) * rng.uniform(0.9, 1.1)
            for s in range(1, 4):
                pts[mcp + s] = pts[mcp + s - 1] + [sp_x / 3.0, -seg]
    elif gesture == "poing":
        pts[2] = [-0.18 * w_scale, -0.18 * h_scale]
        pts[3] = [-0.10 * w_scale, -0.25 * h_scale]
        pts[4] = [-0.02 * w_scale, -0.24 * h_scale]
        for mcp in (5, 9, 13, 17):
            pts[mcp + 1] = pts[mcp] + [0.0, -0.08 * h_scale]
            pts[mcp + 2] = pts[mcp] + [0.0, 0.03 * h_scale]
            pts[mcp + 3] = pts[mcp] + [0.0, 0.11 * h_scale]
    elif gesture == "victoire":
        pts[2] = [-0.16 * w_scale, -0.17 * h_scale]
        pts[3] = [-0.07 * w_scale, -0.24 * h_scale]
        pts[4] = [0.01 * w_scale, -0.22 * h_scale]
        for mcp, sp_x, length in [(5, -0.11, 0.36), (9, 0.10, 0.40)]:
            seg = (length / 3.0) * rng.uniform(0.9, 1.1)
            for s in range(1, 4):
                pts[mcp + s] = pts[mcp + s - 1] + [sp_x / 3.0, -seg]
        for mcp in (13, 17):
            pts[mcp + 1] = pts[mcp] + [0.0, -0.07 * h_scale]
            pts[mcp + 2] = pts[mcp] + [0.0, 0.04 * h_scale]
            pts[mcp + 3] = pts[mcp] + [0.0, 0.11 * h_scale]
    elif gesture == "pouce_leve":
        pts[2] = [-0.16 * w_scale, -0.22 * h_scale]
        pts[3] = [-0.15 * w_scale, -0.37 * h_scale]
        pts[4] = [-0.14 * w_scale, -0.52 * h_scale]
        for mcp in (5, 9, 13, 17):
            pts[mcp + 1] = pts[mcp] + [0.09 * w_scale, -0.02 * h_scale]
            pts[mcp + 2] = pts[mcp] + [0.03 * w_scale, 0.03 * h_scale]
            pts[mcp + 3] = pts[mcp] + [-0.04 * w_scale, 0.06 * h_scale]
    elif gesture == "ok":
        pts[2] = [-0.19 * w_scale, -0.16 * h_scale]
        pts[3] = [-0.16 * w_scale, -0.26 * h_scale]
        pts[4] = [-0.11 * w_scale, -0.31 * h_scale]
        pts[6] = [-0.15 * w_scale, -0.44 * h_scale]
        pts[7] = [-0.13 * w_scale, -0.37 * h_scale]
        pts[8] = [-0.11 * w_scale, -0.31 * h_scale]
        for mcp, sp_x, length in [(9, 0.01, 0.40), (13, 0.05, 0.37), (17, 0.09, 0.31)]:
            seg = (length / 3.0) * rng.uniform(0.9, 1.1)
            for s in range(1, 4):
                pts[mcp + s] = pts[mcp + s - 1] + [sp_x / 3.0, -seg]

    if rng.random() < 0.5:
        pts[:, 0] = -pts[:, 0]
    pts = _rotate_2d(pts, rng.uniform(-0.35, 0.35))
    pts += rng.normal(0.0, 0.018, size=pts.shape).astype(np.float32)
    return pts


def build_or_load_dataset(
    raw_dir: str = "data/raw",
    processed_csv: str = "data/processed/hand_landmarks_dataset.csv",
    synth_per_class: int = 120,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construit les jeux Train/Test à partir des captures réelles augmentées + repères anatomiques."""
    rng = np.random.default_rng(seed)
    preprocessor = FramePreprocessor()
    extractor = HandFeatureExtractor(static_image_mode=True, min_detection_confidence=0.35)

    real_X: List[np.ndarray] = []
    real_y: List[str] = []

    raw_path = Path(raw_dir)
    for label in GESTURE_CLASSES:
        class_dir = raw_path / label
        if class_dir.exists():
            for img_file in sorted(class_dir.glob("*")):
                if img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    img = cv2.imread(str(img_file))
                    if img is not None:
                        prep = preprocessor.preprocess(img)
                        feats, _ = extractor.extract(prep["rgb"])
                        if feats is not None:
                            real_X.append(feats)
                            real_y.append(label)
    extractor.close()

    synth_X: List[np.ndarray] = []
    synth_y: List[str] = []
    for label in GESTURE_CLASSES:
        for _ in range(synth_per_class):
            raw_lms = _generate_anatomical_hand(label, rng)
            synth_X.append(HandFeatureExtractor.normalize_landmarks(raw_lms))
            synth_y.append(label)

    # Split stratifié AVANT augmentation pour éviter toute fuite de données
    if len(real_X) >= 10:
        Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
            np.array(real_X, dtype=np.float32),
            np.array(real_y),
            test_size=0.25,
            random_state=seed,
            stratify=real_y,
        )
    else:
        Xr_tr = np.empty((0, 42), dtype=np.float32)
        Xr_te = np.empty((0, 42), dtype=np.float32)
        yr_tr = np.array([], dtype=str)
        yr_te = np.array([], dtype=str)

    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
        np.array(synth_X, dtype=np.float32),
        np.array(synth_y),
        test_size=0.25,
        random_state=seed,
        stratify=synth_y,
    )

    # Augmentation des échantillons réels d'entraînement
    aug_X_list: List[np.ndarray] = []
    aug_y_list: List[str] = []
    for vec, lbl in zip(Xr_tr, yr_tr):
        aug_X_list.append(vec)
        aug_y_list.append(lbl)
        for a_vec in _augment_feature_vector(vec, rng, n_aug=16):
            aug_X_list.append(a_vec)
            aug_y_list.append(lbl)

    X_train = np.vstack([Xs_tr] + ([np.array(aug_X_list, dtype=np.float32)] if aug_X_list else []))
    y_train = np.concatenate([ys_tr, np.array(aug_y_list, dtype=str)])

    X_test = np.vstack([Xs_te] + ([Xr_te] if len(Xr_te) > 0 else []))
    y_test = np.concatenate([ys_te, yr_te])

    # Sauvegarde CSV complet dans data/processed/
    Path(processed_csv).parent.mkdir(parents=True, exist_ok=True)
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    cols = [f"lm{i}_{axis}" for i in range(21) for axis in ("x", "y")]
    df = pd.DataFrame(X_all, columns=cols)
    df["label"] = y_all
    df.to_csv(processed_csv, index=False)

    print(
        f"[DATA] Dataset prêt : {len(X_all)} échantillons ({len(real_X)} images réelles + "
        f"augmentation & repères 2D) | Train: {len(X_train)} | Test: {len(X_test)}"
    )
    return X_train, X_test, y_train, y_test


def train_and_evaluate(
    model_output_path: str = "models/gesture_classifier.joblib",
    results_dir: str = "results",
) -> Dict:
    X_train, X_test, y_train, y_test = build_or_load_dataset()

    candidates = {
        "SVM (RBF + StandardScaler)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=5.0, gamma="scale", random_state=42),
                        cv=3,
                    ),
                ),
            ]
        ),
        "Random Forest (200 arbres)": Pipeline(
            [
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison_results = {}
    best_name = ""
    best_score = -1.0
    best_model = None
    best_y_pred = None

    print("\n=== Évaluation Comparative (Phase 3 : Apprentissage CPU) ===")
    for name, pipeline in candidates.items():
        t0 = time.perf_counter()
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        pipeline.fit(X_train, y_train)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        t_inf0 = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        inf_per_sample_ms = ((time.perf_counter() - t_inf0) * 1000.0) / len(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="weighted"))

        comparison_results[name] = {
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(acc, 4),
            "test_f1_weighted": round(f1, 4),
            "train_time_ms": round(train_time_ms, 2),
            "inference_ms_per_sample": round(inf_per_sample_ms, 4),
        }

        print(
            f"-> {name:30s} | CV Acc: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%) | "
            f"Test Acc: {acc*100:.2f}% | F1: {f1*100:.2f}% | Inférence: {inf_per_sample_ms:.4f} ms/éch"
        )

        if acc > best_score:
            best_score = acc
            best_name = name
            best_model = pipeline
            best_y_pred = y_pred

    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "classes": list(best_model.classes_),
        "feature_dim": 42,
    }
    joblib.dump(artifact, model_output_path)

    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, best_y_pred, labels=GESTURE_CLASSES)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=GESTURE_CLASSES,
        yticklabels=GESTURE_CLASSES,
    )
    plt.title(f"Matrice de Confusion - {best_name}\n(Test Accuracy: {best_score*100:.2f}%)")
    plt.xlabel("Geste Prédit")
    plt.ylabel("Geste Réel")
    plt.tight_layout()
    plt.savefig(res_path / "confusion_matrix.png", dpi=150)
    plt.close()

    names = list(comparison_results.keys())
    cv_means = [comparison_results[n]["cv_accuracy_mean"] * 100 for n in names]
    test_accs = [comparison_results[n]["test_accuracy"] * 100 for n in names]

    x_pos = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x_pos - width / 2, cv_means, width, label="CV 5-Fold Accuracy (%)", color="#3b82f6")
    plt.bar(x_pos + width / 2, test_accs, width, label="Test Accuracy (%)", color="#10b981")
    plt.ylim(80, 102)
    plt.xticks(x_pos, names)
    plt.ylabel("Accuracy (%)")
    plt.title("Comparaison des Classifieurs CPU (Scikit-Learn)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(res_path / "model_comparison.png", dpi=150)
    plt.close()

    cls_report_text = classification_report(y_test, best_y_pred, digits=4)
    print(f"\n[BEST] Modèle retenu : {best_name} (Sauvegardé dans {model_output_path})")
    print("\n=== Rapport de Classification (Test Set) ===")
    print(cls_report_text)

    summary = {
        "best_model": best_name,
        "classes": list(best_model.classes_),
        "dataset_size": int(len(X_train) + len(X_test)),
        "test_size": int(len(X_test)),
        "models_comparison": comparison_results,
        "classification_report": classification_report(
            y_test, best_y_pred, output_dict=True
        ),
    }
    with open(res_path / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    train_and_evaluate()
