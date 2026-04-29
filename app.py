"""Streamlit GUI for the music genre classifier."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from music_genre_classifier.data import summarize_dataset
from music_genre_classifier.predictor import predict_genre
from music_genre_classifier.trainer import train_model


st.set_page_config(page_title="Music Genre Classifier", page_icon="🎵", layout="wide")

st.title("🎵 Music Genre Classifier")
st.write(
    "Train a CNN on music genre folders or load a saved model to classify a new audio file."
)

mode = st.sidebar.radio(
    "Choose a workflow",
    ["Predict genre", "Train model", "Inspect dataset"],
)

feature_type = st.sidebar.selectbox("Feature type", ["mfcc", "melspec"], index=0)

if mode == "Inspect dataset":
    st.header("Inspect dataset")
    dataset_path = st.text_input(
        "Dataset folder",
        value="Data/genres_original",
        help="Folder containing one subfolder per genre.",
    )

    if st.button("Scan dataset"):
        try:
            summary = summarize_dataset(dataset_path)
            st.success(f"Found {summary['num_files']} files across {summary['num_classes']} classes.")
            counts_df = pd.DataFrame(
                list(summary["counts_by_genre"].items()),
                columns=["genre", "num_files"],
            )
            st.dataframe(counts_df, use_container_width=True)
            st.bar_chart(counts_df.set_index("genre"))
        except Exception as exc:
            st.error(str(exc))


elif mode == "Train model":
    st.header("Train model")
    st.warning(
        "Training can take several minutes. Start with 1-2 epochs to confirm the pipeline works."
    )

    dataset_path = st.text_input("Dataset folder", value="Data/genres_original")
    output_dir = st.text_input("Output artifact folder", value="artifacts/model")

    col1, col2, col3 = st.columns(3)
    with col1:
        model_kind = st.selectbox("Model", ["regularized_cnn", "baseline_cnn", "crnn"])
    with col2:
        epochs = st.number_input("Epochs", min_value=1, max_value=100, value=5)
    with col3:
        batch_size = st.number_input("Batch size", min_value=8, max_value=128, value=32, step=8)

    max_files = st.number_input(
        "Optional max files per genre for quick demo",
        min_value=0,
        max_value=100,
        value=0,
        help="Use 0 to train on all files.",
    )

    if st.button("Start training"):
        try:
            with st.spinner("Extracting features and training model..."):
                metrics = train_model(
                    dataset_dir=dataset_path,
                    output_dir=output_dir,
                    feature_type=feature_type,
                    model_kind=model_kind,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    max_files_per_genre=None if max_files == 0 else int(max_files),
                )
            st.success(f"Training complete. Model saved to {output_dir}")
            st.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
            st.json(metrics)
        except Exception as exc:
            st.error(str(exc))


else:
    st.header("Predict genre")
    st.write("Load a trained model directory and upload an audio file.")

    model_dir = st.text_input("Model artifact folder", value="artifacts/model")
    uploaded_file = st.file_uploader(
        "Upload an audio file",
        type=["wav", "au", "mp3", "flac", "ogg", "m4a"],
    )

    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix or ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = Path(tmp.name)

        st.audio(str(tmp_path))

        if st.button("Classify audio"):
            try:
                with st.spinner("Extracting features and predicting..."):
                    prediction = predict_genre(
                        audio_path=tmp_path,
                        model_dir=model_dir,
                        feature_type=feature_type,
                    )

                st.success(
                    f"Predicted genre: {prediction.label} "
                    f"({prediction.confidence:.2%} confidence)"
                )

                probabilities_df = pd.DataFrame(
                    list(prediction.probabilities.items()),
                    columns=["genre", "probability"],
                )
                st.dataframe(probabilities_df, use_container_width=True)
                st.bar_chart(probabilities_df.set_index("genre"))
            except Exception as exc:
                st.error(str(exc))
