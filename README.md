
# Music Genre Classifier App

A Python machine-learning application for classifying music genres from audio files.

The project provides a complete pipeline for loading genre-organized audio data, extracting audio features, training neural network classifiers, saving model artifacts, and predicting the genre of new audio files through either a command-line interface or a Streamlit web interface.

The application is designed around the GTZAN music genre dataset, where each track belongs to one of 10 music genres.

## Why this project exists

Music collections often contain tracks with missing, inconsistent, or incorrect genre labels. This project provides a simple tool for training and using an audio classification model that can predict the most likely genre of a song based on its audio signal.

The project focuses on making the machine-learning workflow reusable and easy to run outside of a notebook environment.

## Features

- Scan a genre-organized audio dataset
- Extract MFCC or Mel-spectrogram features
- Split each audio track into multiple segments
- Train CNN-based music genre classifiers
- Evaluate model performance
- Save trained models and metadata for later inference
- Predict the genre of a new audio file
- Average predictions across audio segments for more stable results
- Use the project through either a CLI or Streamlit GUI
- Run preprocessing tests with `pytest`

## Project Structure

```text
music-genre-classifier-app/
├── app.py
├── music_genre_classifier/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── features.py
│   ├── models.py
│   ├── predictor.py
│   └── trainer.py
├── tests/
│   ├── test_data.py
│   └── test_features.py
├── examples/
│   ├── sample_dataset_layout.md
│   └── quick_predict.py
├── requirements.txt
├── pyproject.toml
└── .gitignore
