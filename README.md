# Music Genre Classifier App

A deployable Python machine-learning project for classifying music genres from audio files.

This project was refactored from an exploratory music-genre-classification notebook into a reusable application with:

- clean Python modules
- command-line training and prediction
- a Streamlit GUI
- reusable audio feature extraction
- TensorFlow/Keras CNN models
- saved model artifacts for inference
- tests for the preprocessing pipeline

The project is designed around the GTZAN music genre dataset, where each audio track belongs to one of 10 genres.

## Why this project exists

Music libraries can contain thousands of tracks with missing or inconsistent genre labels. This application helps classify short audio clips or full songs by extracting MFCC or Mel-spectrogram features and using a trained neural network model to predict the most likely genre.

## Features

- Scan a genre-organized audio dataset
- Extract MFCC or Mel-spectrogram segments
- Train baseline or regularized CNN models
- Save trained models and metadata
- Predict genre from a new audio file
- Average predictions across audio segments
- View predictions in a simple Streamlit GUI
- Export metrics, label mappings, and training history

## Project structure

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
```

## Dataset format

The training dataset should be organized as one folder per genre:

```text
Data/genres_original/
├── blues/
│   ├── blues.00000.wav
│   └── ...
├── classical/
├── country/
├── disco/
├── hiphop/
├── jazz/
├── metal/
├── pop/
├── reggae/
└── rock/
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the GUI

```bash
streamlit run app.py
```

The GUI supports:

1. inspecting a dataset folder
2. training a model
3. predicting a genre from an uploaded audio file

## Training from the command line

```bash
python -m music_genre_classifier.cli train ./Data/genres_original \
  --output-dir artifacts/regularized_mfcc \
  --feature-type mfcc \
  --model-kind regularized_cnn \
  --epochs 10
```

You can also train with Mel-spectrograms:

```bash
python -m music_genre_classifier.cli train ./Data/genres_original \
  --output-dir artifacts/regularized_melspec \
  --feature-type melspec \
  --model-kind regularized_cnn \
  --epochs 10
```

## Prediction from the command line

```bash
python -m music_genre_classifier.cli predict ./song.wav \
  --model-dir artifacts/regularized_mfcc \
  --top-k 3
```

Example output:

```text
Top predictions:
1. rock      0.62
2. metal     0.21
3. blues     0.08
```

## Model artifacts

After training, the output directory contains:

```text
artifacts/regularized_mfcc/
├── model.keras
├── label_mapping.json
├── audio_config.json
├── metrics.json
└── history.csv
```

## Downloading GTZAN

This project does **not** store Kaggle credentials in code.

Recommended options:

1. Download GTZAN manually from Kaggle and place it under `Data/genres_original`.
2. Use the Kaggle CLI after setting credentials securely in your environment.

Example:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
kaggle datasets download -d andradaolteanu/gtzan-dataset-music-genre-classification
```

Do not commit API keys or credentials to GitHub.

## Running tests

```bash
pytest
```

The tests focus on preprocessing logic so they run without training a neural network.

## Notes

Training a CNN on the full GTZAN dataset can take several minutes depending on your machine. For a quick check, use fewer epochs first:

```bash
python -m music_genre_classifier.cli train ./Data/genres_original --epochs 2
```

## Good next improvements

If you want to make this project stronger, consider adding:

- a confusion matrix visualization in the GUI
- model comparison between MFCC and Mel-spectrogram features
- a small demo model trained for a few epochs
- Docker support
- GitHub Actions for tests
- better audio input validation
