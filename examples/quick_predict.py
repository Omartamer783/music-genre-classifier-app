"""Example prediction script.

Run after training a model:

python examples/quick_predict.py path/to/song.wav artifacts/model
"""

from __future__ import annotations

import sys

from music_genre_classifier.predictor import predict_genre, top_k_predictions


def main():
    if len(sys.argv) != 3:
        print("Usage: python examples/quick_predict.py AUDIO_FILE MODEL_DIR")
        raise SystemExit(1)

    audio_file = sys.argv[1]
    model_dir = sys.argv[2]

    prediction = predict_genre(audio_file, model_dir=model_dir)

    print(f"Best prediction: {prediction.label} ({prediction.confidence:.2%})")
    for label, probability in top_k_predictions(prediction, k=3):
        print(f"{label:12s} {probability:.4f}")


if __name__ == "__main__":
    main()
