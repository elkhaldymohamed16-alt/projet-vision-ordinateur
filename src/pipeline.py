"""
Point d'entrée unifié du pipeline de Reconnaissance de Gestes de la Main (Sujet 1).
Réalisé par : Mohammed Amine Elkhaldy & Elheimer Ayman (Groupe 3 - EMSI Centre 5IAD).
"""

import argparse
from pathlib import Path
import time
import cv2

from src.phase3_training import GESTURE_CLASSES, train_and_evaluate
from src.phase4_inference import HandGestureRecognizer


def capture_webcam_samples(label: str, count: int = 30, camera_index: int = 0) -> None:
    """Utilitaire optionnel pour capturer de vraies images de gestes via webcam."""
    if label not in GESTURE_CLASSES:
        raise ValueError(f"Classe invalide '{label}'. Choix : {GESTURE_CLASSES}")

    save_dir = Path("data/raw") / label
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Webcam indisponible.")

    print(f"[CAPTURE] Préparez le geste '{label}'. Capture de {count} images dans 2s...")
    time.sleep(2.0)
    saved = 0
    while saved < count:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        fname = save_dir / f"{label}_{int(time.time()*1000)}_{saved:03d}.jpg"
        cv2.imwrite(str(fname), frame)
        saved += 1
        cv2.putText(
            frame,
            f"Capture {label}: {saved}/{count}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Capture Dataset", frame)
        if cv2.waitKey(60) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[OK] {saved} images enregistrées dans {save_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline Hand Gesture Recognition (Sujet 1 - EMSI 5IAD)"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "image", "webcam", "capture"],
        default="train",
        help="Mode d'exécution : train | image | webcam | capture",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/samples",
        help="Chemin d'une image ou d'un dossier d'images (pour --mode image)",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="paume",
        help="Classe du geste (pour --mode capture)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=30,
        help="Nombre d'images à capturer (pour --mode capture)",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train_and_evaluate()
    elif args.mode == "image":
        recognizer = HandGestureRecognizer()
        results = recognizer.predict_batch(args.input)
        recognizer.close()
        print(f"[OK] {len(results)} image(s) traitée(s) -> results/predictions/")
        for r in results:
            print(r)
    elif args.mode == "webcam":
        recognizer = HandGestureRecognizer(static_image_mode=False)
        try:
            recognizer.run_webcam()
        finally:
            recognizer.close()
    elif args.mode == "capture":
        capture_webcam_samples(label=args.label, count=args.count)


if __name__ == "__main__":
    main()
