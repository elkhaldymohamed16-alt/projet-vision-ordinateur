"""
Phase 1 : Prétraitement (Preprocessing)
Sujet 1 : Hand Gesture Recognition (Image / Vidéo)

Conformément au cahier des charges :
- Redimensionnement standardisé des frames.
- Conversion en niveaux de gris et égalisation adaptative (CLAHE)
  pour garantir la robustesse face aux variations de luminosité.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import cv2
import numpy as np


@dataclass
class FramePreprocessor:
    target_size: Tuple[int, int] = (640, 480)  # (largeur, hauteur)
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)

    def __post_init__(self) -> None:
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_grid_size,
        )

    def preprocess(self, frame_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Applique le pipeline de prétraitement sur une image BGR.

        Retourne un dictionnaire contenant :
        - 'resized_bgr' : image redimensionnée normalisée en luminance
        - 'gray'        : image en niveaux de gris égalisée (robustesse lumineuse)
        - 'rgb'         : image RGB prête pour l'extraction MediaPipe
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Image d'entrée vide ou invalide.")

        # 1. Redimensionnement uniforme
        resized_bgr = cv2.resize(
            frame_bgr, self.target_size, interpolation=cv2.INTER_AREA
        )

        # 2. Conversion en niveaux de gris + égalisation adaptative (CLAHE)
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        if self.apply_clahe:
            gray = self._clahe.apply(gray)
            # Normalisation de la luminance sur le canal L (espace LAB)
            lab = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            l_eq = self._clahe.apply(l_channel)
            enhanced_bgr = cv2.cvtColor(
                cv2.merge((l_eq, a_channel, b_channel)), cv2.COLOR_LAB2BGR
            )
        else:
            enhanced_bgr = resized_bgr

        # 3. Conversion RGB pour MediaPipe
        rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

        return {
            "resized_bgr": enhanced_bgr,
            "gray": gray,
            "rgb": rgb,
        }
