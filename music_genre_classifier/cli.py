"""Command-line interface for the music genre classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .data import summarize_dataset
from .predictor import predict_genre, top_k_predictions
from .trainer import train_model

app = typer.Typer(help="Music genre classification CLI.")
console = Console()


@app.command()
def scan(dataset_dir: Path):
    """Print a class-distribution summary for a dataset folder."""
    summary = summarize_dataset(dataset_dir)

    table = Table(title="Dataset Summary")
    table.add_column("Genre")
    table.add_column("Files", justify="right")

    for genre, count in summary["counts_by_genre"].items():
        table.add_row(genre, str(count))

    console.print(table)
    console.print(f"Total files: {summary['num_files']}")
    console.print(f"Total classes: {summary['num_classes']}")


@app.command()
def train(
    dataset_dir: Path,
    output_dir: Path = typer.Option(Path("artifacts/model"), help="Directory for trained artifacts."),
    feature_type: str = typer.Option("mfcc", help="Feature type: mfcc or melspec."),
    model_kind: str = typer.Option("regularized_cnn", help="Model kind: baseline_cnn, regularized_cnn, or crnn."),
    epochs: int = typer.Option(10, help="Number of training epochs."),
    batch_size: int = typer.Option(32, help="Batch size."),
    learning_rate: float = typer.Option(0.001, help="Adam learning rate."),
    max_files_per_genre: Optional[int] = typer.Option(None, help="Optional quick-demo limit per genre."),
):
    """Train a model from a genre-organized dataset folder."""
    console.print("[bold]Starting training...[/bold]")
    metrics = train_model(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        feature_type=feature_type,
        model_kind=model_kind,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_files_per_genre=max_files_per_genre,
    )

    console.print(f"[green]Training complete.[/green] Artifacts saved to: {output_dir}")
    console.print(f"Test accuracy: {metrics['accuracy']:.4f}")


@app.command()
def predict(
    audio_file: Path,
    model_dir: Path = typer.Option(Path("artifacts/model"), help="Directory containing model artifacts."),
    feature_type: str = typer.Option("mfcc", help="Feature type used during training: mfcc or melspec."),
    top_k: int = typer.Option(3, help="Number of predictions to print."),
):
    """Predict the genre of one audio file."""
    prediction = predict_genre(audio_file, model_dir=model_dir, feature_type=feature_type)

    table = Table(title=f"Prediction: {audio_file.name}")
    table.add_column("Rank", justify="right")
    table.add_column("Genre")
    table.add_column("Probability", justify="right")

    for rank, (label, probability) in enumerate(top_k_predictions(prediction, k=top_k), start=1):
        table.add_row(str(rank), label, f"{probability:.4f}")

    console.print(table)
    console.print(f"Best prediction: [bold]{prediction.label}[/bold] ({prediction.confidence:.2%})")


if __name__ == "__main__":
    app()
