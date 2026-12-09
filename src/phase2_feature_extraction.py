"""
Phase 2 : Extraction de Caractéristiques (Feature Extraction)
Sujet 1 : Hand Gesture Recognition (Image / Vidéo)

Conformément au cahier des charges :
- Extraction des coordonnées des 21 points clés (landmarks 3D) de la main
  via MediaPipe Hands sur CPU.
- Normalisation géométrique (translation par rapport au poignet + mise à l'échelle)
  produisant un vecteur descripteur de 63 caractéristiques (21 x 3).
"""

from pathlib import Path
from typing import Optional, Tuple
import urllib.request
import cv2
import mediapipe as mp
import numpy as np

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Pouce
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Majeur
    (9, 13), (13, 14), (14, 15), (15, 16), # Annulaire
    (13, 17), (17, 18), (18, 19), (19, 20),# Auriculaire
    (0, 17),                               # Paume
]

TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


class HandFeatureExtractor:
    """Extracteur de points clés de la main basé sur MediaPipe Hands (CPU)."""

    FEATURE_DIM = 63  # 21 landmarks * 3 coordonnées (x, y, z)

    def __init__(
        self,
        static_image_mode: bool = True,
        min_detection_confidence: float = 0.5,
        model_path: str = "models/hand_landmarker.task",
    ) -> None:
        self.static_image_mode = static_image_mode
        self.min_detection_confidence = min_detection_confidence
        self.use_legacy_solutions = hasattr(mp, "solutions") and hasattr(
            mp.solutions, "hands"
        )

        if self.use_legacy_solutions:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=0.5,
            )
            self._landmarker = None
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            task_file = Path(model_path)
            task_file.parent.mkdir(parents=True, exist_ok=True)
            if not task_file.exists():
                urllib.request.urlretrieve(TASK_MODEL_URL, str(task_file))

            base_options = mp_python.BaseOptions(model_asset_path=str(task_file))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=min_detection_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._hands = None

    @staticmethod
    def normalize_landmarks(landmarks_xyz: np.ndarray) -> np.ndarray:
        """
        Normalise les 21 points clés (21, 3) :
        1. Centrage sur le poignet (landmark 0) -> invariance en translation.
        2. Division par la distance maximale -> invariance à l'échelle / distance caméra.
        """
        wrist = landmarks_xyz[0].copy()
        centered = landmarks_xyz - wrist
        max_dist = np.max(np.linalg.norm(centered, axis=1))
        if max_dist > 1e-6:
            normalized = centered / max_dist
        else:
            normalized = centered
        return normalized.flatten().astype(np.float32)

    def extract(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extrait le vecteur normalisé (63,) et les coordonnées brutes (21, 3) depuis une image RGB.
        Retourne (None, None) si aucune main n'est détectée.
        """
        raw_landmarks = None

        if self.use_legacy_solutions:
            results = self._hands.process(image_rgb)
            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                raw_landmarks = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                    dtype=np.float32,
                )
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = self._landmarker.detect(mp_image)
            if results.hand_landmarks:
                hand_lms = results.hand_landmarks[0]
                raw_landmarks = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms],
                    dtype=np.float32,
                )

        if raw_landmarks is None:
            return None, None

        features = self.normalize_landmarks(raw_landmarks)
        return features, raw_landmarks

    @staticmethod
    def draw_landmarks(
        image_bgr: np.ndarray, raw_landmarks: np.ndarray
    ) -> np.ndarray:
        """Dessine le squelette et les 21 repères de la main sur l'image BGR."""
        annotated = image_bgr.copy()
        h, w, _ = annotated.shape
        points = [
            (int(lm[0] * w), int(lm[1] * h)) for lm in raw_landmarks
        ]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(annotated, points[start_idx], points[end_idx], (0, 220, 120), 2)

        for idx, (px, py) in enumerate(points):
            color = (0, 140, 255) if idx == 0 else (255, 80, 50)
            cv2.circle(annotated, (px, py), 4, color, -1)

        return annotated

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
        if self._landmarker is not None:
            self._landmarker.close()
