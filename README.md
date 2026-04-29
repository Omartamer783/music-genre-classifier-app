# Music Genre Classifier App

A Python machine-learning application for classifying music genres from audio files.

The project provides a complete pipeline for loading genre-organized audio data, extracting audio features, training neural network classifiers, saving model artifacts, and predicting the genre of new audio files through either a command-line interface or a Streamlit web interface.

The application is designed around the GTZAN music genre dataset, where each track belongs to one of 10 music genres.

## Why this project exists

Music collections can contain tracks with missing, inconsistent, or incorrect genre labels. This project provides a simple tool for training and using an audio classification model that can predict the most likely genre of a song based on its audio signal.

The project focuses on making the machine-learning workflow reusable, organized, and easy to run as a standalone application.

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

## Application Screenshots

### Dataset Inspection

The app can scan a genre-organized dataset and show the number of audio files available in each class.

![Inspect Dataset Page](docs/images/inspect_dataset_page.png)

### Genre Prediction

After training or loading a saved model, the app can classify an uploaded audio file and display the predicted genre with class probabilities.

![Predict Genre Page](docs/images/predict_genre_page.png)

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
├── docs/
│   └── images/
│       ├── inspect_dataset_page.png
│       └── predict_genre_page.png
├── requirements.txt
├── pyproject.toml
└── .gitignore
