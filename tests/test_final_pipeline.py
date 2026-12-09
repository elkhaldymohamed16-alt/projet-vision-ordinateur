"""
Tests Finaux de Validation du Pipeline Complet (Phases 1 -> 2 -> 3 -> 4)
Projet Academique Vision par Ordinateur - EMSI Centre 5IAD (Groupe 3)
Realise par : Mohammed Amine Elkhaldy & Elheimer Ayman
"""

import json
import unittest
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.phase1_preprocessing import FramePreprocessor
from src.phase2_feature_extraction import HandFeatureExtractor
from src.phase3_training import GESTURE_CLASSES, train_and_evaluate
from src.phase4_inference import HandGestureRecognizer


class TestFinalVisionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = train_and_evaluate()
        cls.recognizer = HandGestureRecognizer(
            model_path="models/gesture_classifier.joblib",
            static_image_mode=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.recognizer.close()

    def test_01_project_structure_and_artifacts(self) -> None:
        required_files = [
            "src/phase1_preprocessing.py",
            "src/phase2_feature_extraction.py",
            "src/phase3_training.py",
            "src/phase4_inference.py",
            "src/pipeline.py",
            "models/gesture_classifier.joblib",
            "data/processed/hand_landmarks_dataset.csv",
            "results/confusion_matrix.png",
            "results/model_comparison.png",
            "results/training_report.json",
        ]
        for fpath in required_files:
            self.assertTrue(Path(fpath).exists(), f"Fichier livrable manquant : {fpath}")

    def test_02_phase1_preprocessing_lighting_robustness(self) -> None:
        prep_clahe = FramePreprocessor(target_size=(640, 480), apply_clahe=True)
        prep_raw = FramePreprocessor(target_size=(640, 480), apply_clahe=False)

        # Image sombre mais structuree (forme faible contraste sur fond sombre)
        dark_frame = np.full((1080, 1920, 3), 15, dtype=np.uint8)
        cv2.circle(dark_frame, (960, 540), 260, (35, 35, 35), -1)

        res_clahe = prep_clahe.preprocess(dark_frame)
        res_raw = prep_raw.preprocess(dark_frame)

        self.assertEqual(res_clahe["resized_bgr"].shape, (480, 640, 3))
        self.assertEqual(res_clahe["gray"].shape, (480, 640))
        self.assertEqual(res_clahe["rgb"].shape, (480, 640, 3))
        self.assertGreater(float(res_clahe["gray"].std()), float(res_raw["gray"].std()))

    def test_03_phase2_landmark_invariance(self) -> None:
        rng = np.random.default_rng(123)
        base_lms = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)

        vec_original = HandFeatureExtractor.normalize_landmarks(base_lms)
        shifted_scaled = (base_lms * 2.5) + np.array([12.0, -7.5, 3.2], dtype=np.float32)
        vec_transformed = HandFeatureExtractor.normalize_landmarks(shifted_scaled)

        self.assertEqual(vec_original.shape, (42,))
        np.testing.assert_allclose(vec_original, vec_transformed, atol=1e-5)

    def test_04_phase3_model_performance(self) -> None:
        best_name = self.summary["best_model"]
        metrics = self.summary["models_comparison"][best_name]

        self.assertGreaterEqual(metrics["test_accuracy"], 0.92)
        self.assertGreaterEqual(metrics["test_f1_weighted"], 0.92)
        self.assertLess(metrics["inference_ms_per_sample"], 10.0)

        artifact = joblib.load("models/gesture_classifier.joblib")
        self.assertEqual(set(artifact["classes"]), set(GESTURE_CLASSES))
        self.assertEqual(artifact["feature_dim"], 42)

    def test_05_phase4_end_to_end_inference_and_latency(self) -> None:
        records = self.recognizer.predict_batch(
            input_path="data/samples",
            output_dir="results/predictions",
        )
        self.assertGreaterEqual(len(records), 1)

        for rec in records:
            self.assertTrue(Path(rec["output_image"]).exists())
            self.assertLess(rec["latency_ms"], 500.0)
            if rec["file"] == "sample_aucune_main.jpg":
                self.assertFalse(rec["hand_detected"])
                self.assertEqual(rec["gesture"], "aucune_main")

        with open("results/final_validation_report.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "status": "PASSED",
                    "best_model": self.summary["best_model"],
                    "predictions_samples": records,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
