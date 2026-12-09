"""
Phase 3 : Apprentissage / Entraînement (Learning)
Sujet 1 : Hand Gesture Recognition (Image / Vidéo)

Conformément au cahier des charges :
- Entraînement de classifieurs SVM et Random Forest sous Scikit-Learn
  sur les coordonnées normalisées des 21 points clés (63 caractéristiques).
- Évaluation comparative (Accuracy, Precision, Recall, F1-Score, Cross-Validation)
  et sauvegarde du meilleur modèle + graphiques dans results/.
"""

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


def _rotate_landmarks_3d(
    landmarks: np.ndarray, rx: float, ry: float, rz: float
) -> np.ndarray:
    """Applique une rotation 3D réaliste (pitch, yaw, roll) aux 21 repères de la main."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)

    rot = rot_z @ rot_y @ rot_x
    return landmarks @ rot.T


def _generate_anatomical_hand(gesture: str, rng: np.random.Generator) -> np.ndarray:
    """
    Génère un squelette anatomique réaliste de 21 points clés MediaPipe (21, 3)
    avec variabilité morphologique, flexion partielle et bruit de détection caméra.
    """
    pts = np.zeros((21, 3), dtype=np.float32)

    palm_scale = rng.uniform(0.80, 1.20)
    pts[0] = [0.0, 0.0, 0.0]
    pts[1] = [-0.18 * palm_scale, -0.08 * palm_scale, 0.01]
    pts[5] = [-0.14 * palm_scale, -0.35 * palm_scale, 0.00]
    pts[9] = [-0.04 * palm_scale, -0.38 * palm_scale, 0.00]
    pts[13] = [0.06 * palm_scale, -0.36 * palm_scale, 0.00]
    pts[17] = [0.15 * palm_scale, -0.32 * palm_scale, 0.01]

    configs = {
        "paume": {
            "thumb": (1.00, -0.22, -0.02),
            "index": (1.00, -0.07, -0.01),
            "middle": (1.05, 0.00, -0.01),
            "ring": (0.98, 0.06, -0.01),
            "pinky": (0.92, 0.12, -0.01),
        },
        "poing": {
            "thumb": (0.38, 0.07, -0.09),
            "index": (0.16, 0.01, -0.10),
            "middle": (0.14, 0.00, -0.11),
            "ring": (0.15, -0.01, -0.10),
            "pinky": (0.17, -0.02, -0.09),
        },
        "victoire": {
            "thumb": (0.40, 0.08, -0.08),
            "index": (1.00, -0.10, -0.01),
            "middle": (1.02, 0.09, -0.01),
            "ring": (0.18, -0.01, -0.10),
            "pinky": (0.19, -0.02, -0.09),
        },
        "pouce_leve": {
            "thumb": (1.05, -0.12, -0.02),
            "index": (0.18, 0.02, -0.10),
            "middle": (0.16, 0.01, -0.10),
            "ring": (0.16, 0.00, -0.10),
            "pinky": (0.17, -0.01, -0.09),
        },
        "ok": {
            "thumb": (0.60, 0.05, -0.06),
            "index": (0.50, -0.04, -0.06),
            "middle": (0.98, 0.02, -0.01),
            "ring": (0.95, 0.07, -0.01),
            "pinky": (0.90, 0.12, -0.01),
        },
    }

    cfg = configs[gesture]
    flex_jitter = rng.uniform(0.84, 1.12)

    ext, sp_x, z_c = cfg["thumb"]
    ext *= flex_jitter
    if gesture == "pouce_leve":
        pts[2] = pts[1] + np.array([-0.06, -0.12 * ext, z_c * 0.4])
        pts[3] = pts[2] + np.array([-0.03, -0.14 * ext, z_c * 0.7])
        pts[4] = pts[3] + np.array([-0.01, -0.14 * ext, z_c])
    else:
        pts[2] = pts[1] + np.array([sp_x * 0.45, -0.10 * ext, z_c * 0.4])
        pts[3] = pts[2] + np.array([sp_x * 0.40, -0.10 * ext, z_c * 0.7])
        pts[4] = pts[3] + np.array([sp_x * 0.35, -0.09 * ext, z_c])

    finger_specs = [
        ("index", 5, 0.36),
        ("middle", 9, 0.40),
        ("ring", 13, 0.37),
        ("pinky", 17, 0.31),
    ]
    for name, mcp_idx, full_len in finger_specs:
        ext, sp_x, z_c = cfg[name]
        f_ext = ext * rng.uniform(0.82, 1.15)
        seg_len = (full_len / 3.0) * rng.uniform(0.88, 1.12)
        for step in range(1, 4):
            idx = mcp_idx + step
            if f_ext > 0.68:
                dy = -seg_len * f_ext
                dx = sp_x / 3.0
                dz = z_c * (step / 3.0)
            else:
                dy = -seg_len * 0.25 if step == 1 else seg_len * 0.28
                dx = sp_x * 0.2
                dz = z_c * (step / 2.5)
            pts[idx] = pts[idx - 1] + np.array([dx, dy, dz], dtype=np.float32)

    if gesture == "ok":
        contact = 0.5 * (pts[4] + pts[8])
        pts[4] = contact + rng.normal(0, 0.022, size=3)
        pts[8] = contact + rng.normal(0, 0.022, size=3)

    # Inclinaison 3D prononcée (angles variés devant la caméra)
    rx = rng.uniform(-0.55, 0.55)
    ry = rng.uniform(-0.60, 0.60)
    rz = rng.uniform(-0.45, 0.45)
    pts = _rotate_landmarks_3d(pts, rx, ry, rz)

    # Bruit réaliste de détection MediaPipe
    pts += rng.normal(0.0, 0.032, size=pts.shape).astype(np.float32)
    return pts


def build_or_load_dataset(
    raw_dir: str = "data/raw",
    processed_csv: str = "data/processed/hand_landmarks_dataset.csv",
    samples_per_class: int = 350,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construit le dataset normalisé (images réelles de data/raw + landmarks 3D)."""
    X_list: List[np.ndarray] = []
    y_list: List[str] = []

    raw_path = Path(raw_dir)
    preprocessor = FramePreprocessor()
    extractor = HandFeatureExtractor(static_image_mode=True)

    real_images_count = 0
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
                            X_list.append(feats)
                            y_list.append(label)
                            real_images_count += 1
    extractor.close()

    rng = np.random.default_rng(seed)
    for label in GESTURE_CLASSES:
        for _ in range(samples_per_class):
            raw_lms = _generate_anatomical_hand(label, rng)
            norm_feats = HandFeatureExtractor.normalize_landmarks(raw_lms)
            X_list.append(norm_feats)
            y_list.append(label)

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list)

    Path(processed_csv).parent.mkdir(parents=True, exist_ok=True)
    cols = [f"lm{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    df.to_csv(processed_csv, index=False)

    print(
        f"[DATA] Dataset prêt : {len(X)} échantillons ({real_images_count} images réelles + "
        f"{len(X) - real_images_count} vecteurs landmarks) | {len(GESTURE_CLASSES)} classes."
    )
    return X, y


def train_and_evaluate(
    model_output_path: str = "models/gesture_classifier.joblib",
    results_dir: str = "results",
) -> Dict:
    """Entraîne SVM et Random Forest, compare leurs performances et sauvegarde le meilleur."""
    X, y = build_or_load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "SVM (RBF + StandardScaler)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=3.0, gamma="scale", random_state=42),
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
        "classes": GESTURE_CLASSES,
        "feature_dim": 63,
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
        "classes": GESTURE_CLASSES,
        "dataset_size": int(len(X)),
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
