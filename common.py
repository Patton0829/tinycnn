"""Read the shared Maoming dataset and export diagnose-compatible job results."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from artifacts import (
    append_log, load_image, load_labels, output_directory, output_lock,
    staged_artifacts, start_training_output, write_json, write_predictions,
)


@dataclass
class Dataset:
    pixels: np.ndarray
    truth: np.ndarray
    validation: np.ndarray
    records: list[dict]
    classes: list[str]
    labels: dict

    @property
    def training(self):
        return ~self.validation


def load_dataset(directory, size, *, validation_only=False):
    labels = load_labels(directory.parent / f"{directory.name}_labels.json")
    index_path = directory.parent / f"{directory.name}_index.csv"
    classes = sorted(labels)
    groups = {name: [] for name in classes}
    with index_path.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            groups[record["class_name"]].append(record)

    pixels, records, truth, validation = [], [], [], []
    for class_id, (name, group) in enumerate(groups.items()):
        group.sort(key=lambda record: record["image"])
        # Match diagnose's Keras split: the first 30% of sorted files per class.
        validation_count = int(0.3 * len(group))
        if not 0 < validation_count < len(group):
            raise ValueError(f"Class {name} needs enough images for both splits")
        if validation_only:
            group = group[:validation_count]
        for sample, record in enumerate(group):
            relative = Path(record["image"])
            if relative.parts != (name, relative.name):
                raise ValueError(f"Invalid indexed image path: {relative}")
            pixels.append(load_image(directory / relative, size))
            records.append(record)
            truth.append(class_id)
            validation.append(sample < validation_count)
    return Dataset(
        np.asarray(pixels) / 255.0,
        np.asarray(truth),
        np.asarray(validation),
        records,
        classes,
        labels,
    )


def diagnosis_records(items):
    return [
        {
            "sample_id": f"{item['domain']}:{item['image']}",
            "image": f"data/images/{item['domain']}/{item['image']}",
            "raw_file": item["raw_file"],
            "raw_sample_index": int(item["sample_index"]),
        }
        for item in items
    ]


def load_validation(directory, size, indices):
    dataset = load_dataset(directory, size, validation_only=True)
    if not set(dataset.classes) <= indices.keys():
        raise ValueError("The model is missing Maoming classes; supply matching images with --data-dir")
    class_ids = np.asarray([indices[name] for name in dataset.classes])
    return dataset.pixels, diagnosis_records(dataset.records), class_ids[dataset.truth]


class RunOutput:
    def __init__(self, directory, epochs, artifact_root):
        self.directory = directory
        self.artifact_root = artifact_root
        self.epochs = epochs
        self.history = directory / "training.jsonl"
        self.accuracy, self.loss = {}, {}

    def log(self, message):
        append_log(self.directory, message)
        print(message, flush=True)

    def log_metrics(self, accuracy, loss, val_accuracy, val_loss):
        epoch = len(self.accuracy) + 1
        row = {
            "fit_index": 1,
            "epoch": epoch,
            "accuracy": float(accuracy),
            "loss": float(loss),
            "val_accuracy": float(val_accuracy),
            "val_loss": float(val_loss),
        }
        with self.history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.accuracy[epoch], self.loss[epoch] = row["accuracy"], row["loss"]
        write_json(self.directory, "acc_data.json", self.accuracy)
        write_json(self.directory, "loss_data.json", self.loss)
        self.log(
            f"Epoch {epoch}/{self.epochs} - loss: {loss:.4f} - accuracy: {accuracy:.4f}"
            f" - val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f}"
        )

    def log_probabilities(self, dataset, probabilities):
        predicted = probabilities.argmax(axis=1)
        labels = np.arange(len(dataset.classes))
        training, validation = dataset.training, dataset.validation
        self.log_metrics(
            accuracy_score(dataset.truth[training], predicted[training]),
            log_loss(dataset.truth[training], probabilities[training], labels=labels),
            accuracy_score(dataset.truth[validation], predicted[validation]),
            log_loss(dataset.truth[validation], probabilities[validation], labels=labels),
        )

def run_training(name, size, train):
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=f"Train {name} on the shared Maoming images")
    parser.add_argument("--data-dir", type=Path, default=folder / "data/images/maoming")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    dataset = load_dataset(args.data_dir.resolve(), size)
    directory = output_directory(args.output)
    with output_lock(directory):
        start_training_output(directory)
        with staged_artifacts(directory, "model", "diagnosis") as staged:
            output = RunOutput(directory, args.epochs, staged)
            write_json(directory, "run_config.json", {
                "algorithm": name,
                "data_dir": str(args.data_dir.resolve()),
                "image_size": size,
                "classes": dataset.classes,
                "training_samples": int(dataset.training.sum()),
                "validation_samples": int(dataset.validation.sum()),
                "epochs": args.epochs,
                "seed": args.seed,
            })
            output.log(f"[run] {name}; {dataset.training.sum()} train, {dataset.validation.sum()} validation; {directory}")
            probabilities = train(dataset, args.epochs, args.seed, output)
            records = diagnosis_records(dataset.records[i] for i in np.flatnonzero(dataset.validation))
            write_predictions(
                staged, records, probabilities[dataset.validation], dataset.classes, dataset.labels,
                algorithm=name, split="validation", truth=dataset.truth[dataset.validation],
            )
        output.log(f"[done] {directory}")
