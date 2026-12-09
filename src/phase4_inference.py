"""
Phase 4 : Reconnaissance / Inférence (Recognition)
Sujet 1 : Hand Gesture Recognition (Image / Vidéo)

Conformément au cahier des charges :
- Classification en temps réel des gestes sur CPU (image statique, vidéo ou webcam).
- Affichage visuel des 21 points clés, de la classe prédite, du score de confiance
  et du temps d'inférence total (en ms / FPS).
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import joblib
import numpy as np

from src.phase1_preprocessing import FramePreprocessor
from src.phase2_feature_extraction import HandFeatureExtractor


@dataclass
class GesturePrediction:
    hand_detected: bool
    gesture: str
    confidence: float
    latency_ms: float
    annotated_bgr: np.ndarray


class HandGestureRecognizer:
    """Pipeline complet d'inférence CPU (Phases 1 -> 2 -> 3 -> 4)."""

    def __init__(
        self,
        model_path: str = "models/gesture_classifier.joblib",
        confidence_threshold: float = 0.45,
        static_image_mode: bool = True,
    ) -> None:
        artifact = joblib.load(model_path)
        self.classifier = artifact["model"]
        self.model_name = artifact["model_name"]
        self.classes = artifact["classes"]
        self.confidence_threshold = confidence_threshold

        self.preprocessor = FramePreprocessor()
        self.extractor = HandFeatureExtractor(static_image_mode=static_image_mode)

    def predict_frame(self, frame_bgr: np.ndarray) -> GesturePrediction:
        """Exécute les 4 phases sur une frame BGR et retourne la prédiction annotée."""
        t0 = time.perf_counter()

        # Phase 1 : Prétraitement
        prep = self.preprocessor.preprocess(frame_bgr)
        display_img = prep["resized_bgr"].copy()

        # Phase 2 : Extraction des 21 points clés (MediaPipe CPU)
        features, raw_landmarks = self.extractor.extract(prep["rgb"])

        if features is None or raw_landmarks is None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            cv2.putText(
                display_img,
                "Aucune main detectee",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2,
            )
            return GesturePrediction(
                hand_detected=False,
                gesture="aucune_main",
                confidence=0.0,
                latency_ms=round(latency_ms, 2),
                annotated_bgr=display_img,
            )

        # Phase 3/4 : Prédiction par le classifieur entraîné
        probs = self.classifier.predict_proba(features.reshape(1, -1))[0]
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        gesture = (
            str(self.classes[best_idx])
            if confidence >= self.confidence_threshold
            else "incertain"
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(latency_ms, 1e-3)

        # Annotation visuelle (squelette + boîte englobante + bandeau de prédiction)
        display_img = HandFeatureExtractor.draw_landmarks(display_img, raw_landmarks)
        h, w, _ = display_img.shape
        xs = (raw_landmarks[:, 0] * w).astype(int)
        ys = (raw_landmarks[:, 1] * h).astype(int)
        x1, y1 = max(0, int(xs.min()) - 18), max(0, int(ys.min()) - 18)
        x2, y2 = min(w - 1, int(xs.max()) + 18), min(h - 1, int(ys.max()) + 18)
        cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 220, 120), 2)

        cv2.rectangle(display_img, (0, 0), (w, 48), (25, 25, 25), -1)
        banner = (
            f"Geste: {gesture.upper()} ({confidence*100:.1f}%) | "
            f"{latency_ms:.1f} ms ({fps:.0f} FPS)"
        )
        cv2.putText(
            display_img,
            banner,
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (80, 255, 140),
            2,
        )

        return GesturePrediction(
            hand_detected=True,
            gesture=gesture,
            confidence=round(confidence, 4),
            latency_ms=round(latency_ms, 2),
            annotated_bgr=display_img,
        )

    def predict_batch(
        self, input_path: str, output_dir: str = "results/predictions"
    ) -> List[Dict]:
        """Traite une image unique ou un dossier d'images et sauvegarde les sorties annotées."""
        src = Path(input_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        files = (
            [src]
            if src.is_file()
            else sorted(
                p
                for p in src.glob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
        )

        records: List[Dict] = []
        for fpath in files:
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            pred = self.predict_frame(img)
            save_path = out_dir / f"pred_{fpath.name}"
            cv2.imwrite(str(save_path), pred.annotated_bgr)
            records.append(
                {
                    "file": fpath.name,
                    "hand_detected": pred.hand_detected,
                    "gesture": pred.gesture,
                    "confidence": pred.confidence,
                    "latency_ms": pred.latency_ms,
                    "output_image": str(save_path),
                }
            )
        return records

    def run_webcam(self, camera_index: int = 0) -> None:
        """Lance la reconnaissance temps réel depuis la webcam (touche 'q' pour quitter)."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Impossible d'ouvrir la caméra (index {camera_index}). "
                "Vérifiez la webcam ou utilisez --mode image."
            )

        print("[INFO] Webcam démarrée. Appuyez sur 'q' pour quitter.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)  # Effet miroir naturel
                pred = self.predict_frame(frame)
                cv2.imshow("EMSI 5IAD - Hand Gesture Recognition (CPU)", pred.annotated_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def close(self) -> None:
        self.extractor.close()
