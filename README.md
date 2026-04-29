## Dataset Format

The training dataset should be organized with one folder per genre:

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

Each genre folder should contain audio files belonging to that genre.

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Project

The project can be used in two ways:

1. Through the Streamlit web interface
2. Through the command-line interface

## Run the Streamlit Web App

From the project root folder, run:

```bash
streamlit run app.py
```

The app will open in your browser, usually at:

```text
http://localhost:8501
```

The web app supports three workflows:

- **Inspect dataset**: scan the dataset folder and show how many audio files exist in each genre.
- **Train model**: train a CNN-based model using MFCC or Mel-spectrogram features.
- **Predict genre**: upload an audio file and classify its genre using a saved model.

Example dataset path:

```text
Data/genres_original
```

Example model artifact path:

```text
artifacts/regularized_mfcc
```

## Training from the Web App

1. Run the app:

```bash
streamlit run app.py
```

2. Choose **Train model** from the sidebar.

3. Enter the dataset path, for example:

```text
Data/genres_original
```

4. Choose the feature type:

```text
mfcc
```

or:

```text
melspec
```

5. Choose the model type, number of epochs, and batch size.

6. Click **Train model**.

For a quick test, use a small number of epochs and limit the number of files per genre.

Example quick settings:

```text
Feature type: mfcc
Model kind: regularized_cnn
Epochs: 2
Batch size: 32
Max files per genre: 10
```

## Command-Line Interface

The project also includes a CLI so the application can be used without the Streamlit interface.

Run CLI commands from the project root folder using:

```bash
python -m music_genre_classifier.cli
```

## Inspect a Dataset from the CLI

Use this command to scan a genre-organized dataset:

```bash
python -m music_genre_classifier.cli scan ./Data/genres_original
```

Example output:

```text
Dataset summary:
blues: 100 files
classical: 100 files
country: 100 files
disco: 100 files
hiphop: 100 files
jazz: 100 files
metal: 100 files
pop: 100 files
reggae: 100 files
rock: 100 files
```

## Training from the Command Line

Train a model using MFCC features:

```bash
python -m music_genre_classifier.cli train ./Data/genres_original \
  --output-dir artifacts/regularized_mfcc \
  --feature-type mfcc \
  --model-kind regularized_cnn \
  --epochs 10 \
  --batch-size 32
```

Train a model using Mel-spectrogram features:

```bash
python -m music_genre_classifier.cli train ./Data/genres_original \
  --output-dir artifacts/regularized_melspec \
  --feature-type melspec \
  --model-kind regularized_cnn \
  --epochs 10 \
  --batch-size 32
```

For a quick test run:

```bash
python -m music_genre_classifier.cli train ./Data/genres_original \
  --output-dir artifacts/test_model \
  --feature-type mfcc \
  --model-kind regularized_cnn \
  --epochs 2 \
  --batch-size 32 \
  --max-files-per-genre 10
```

## Prediction from the Web App

1. Run the app:

```bash
streamlit run app.py
```

2. Choose **Predict genre** from the sidebar.

3. Select the same feature type used during training.

4. Enter the model directory, for example:

```text
artifacts/regularized_mfcc
```

5. Upload an audio file.

6. Click **Classify audio**.

The app will display the predicted genre, confidence score, and class probabilities.

## Prediction from the Command Line

After training a model, classify a new audio file with:

```bash
python -m music_genre_classifier.cli predict ./song.wav \
  --model-dir artifacts/regularized_mfcc \
  --feature-type mfcc \
  --top-k 3
```

Example output:

```text
Top predictions:
1. classical  0.9515
2. country    0.0209
3. jazz       0.0193
```

Make sure the `--feature-type` used during prediction matches the feature type used during training.

For example, if the model was trained with:

```text
mfcc
```

then prediction should also use:

```text
mfcc
```

## Model Artifacts

After training, the selected output directory contains:

```text
artifacts/regularized_mfcc/
├── model.keras
├── label_mapping.json
├── audio_config.json
├── metrics.json
└── history.csv
```

These files are used during prediction:

- `model.keras` stores the trained neural network.
- `label_mapping.json` stores the relationship between genre names and numeric labels.
- `audio_config.json` stores the audio preprocessing settings.
- `metrics.json` stores evaluation results.
- `history.csv` stores the training history.

## Downloading the GTZAN Dataset

This project does not include the GTZAN dataset or any Kaggle credentials.

You can download the dataset from Kaggle by searching for:

```text
GTZAN Dataset - Music Genre Classification
```

After downloading and extracting it, place the `genres_original` folder under:

```text
Data/genres_original/
```

Do not commit datasets, trained models, API keys, or credentials to GitHub.

## Running Tests

Run the tests with:

```bash
pytest
```

The tests focus on dataset discovery and audio preprocessing logic, so they can run without training a neural network.

## Typical Local Workflow

A typical workflow using the web app is:

```bash
# 1. Activate the virtual environment
.venv\Scripts\activate

# 2. Run the web app
streamlit run app.py
```

A typical workflow using the CLI is:

```bash
# 1. Inspect the dataset
python -m music_genre_classifier.cli scan ./Data/genres_original

# 2. Train a model
python -m music_genre_classifier.cli train ./Data/genres_original \
  --output-dir artifacts/regularized_mfcc \
  --feature-type mfcc \
  --model-kind regularized_cnn \
  --epochs 10

# 3. Predict a genre
python -m music_genre_classifier.cli predict ./song.wav \
  --model-dir artifacts/regularized_mfcc \
  --feature-type mfcc \
  --top-k 3
```

## Technical Overview

The training pipeline follows these steps:

```text
Audio dataset
    ↓
Dataset scanner
    ↓
Audio loading
    ↓
Segmentation
    ↓
MFCC or Mel-spectrogram feature extraction
    ↓
CNN model training
    ↓
Evaluation
    ↓
Saved model artifacts
```

The prediction pipeline follows these steps:

```text
Input audio file
    ↓
Audio loading
    ↓
Segmentation
    ↓
Feature extraction
    ↓
Segment-level predictions
    ↓
Averaged probabilities
    ↓
Final genre prediction
```
## Application Screenshots

### Dataset Inspection

The app can scan a genre-organized dataset and show the number of audio files available in each class.

![Inspect Dataset Page](images/Screenshot 2026-04-29 180455.png)

### Genre Prediction

After training or loading a saved model, the app can classify an uploaded audio file and display the predicted genre with class probabilities.

![Predict Genre Page](docs/images/predict_genre_page.png)
## Future Improvements

Possible improvements include:

- Confusion matrix visualization in the Streamlit interface
- Model comparison between MFCC and Mel-spectrogram features
- Docker support
- GitHub Actions for automated tests
- More detailed audio input validation
- Support for additional audio datasets
