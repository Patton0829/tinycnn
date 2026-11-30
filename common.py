"""Read the shared Maoming dataset and export diagnose-compatible job results."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score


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


def load_dataset(directory, size):
    labels_path = directory.parent / f"{directory.name}_labels.json"
    index_path = directory.parent / f"{directory.name}_index.csv"
    labels = {
        label["class_name"]: label
        for label in json.loads(labels_path.read_text(encoding="utf-8"))
    }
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
        for sample, record in enumerate(group):
            relative = Path(record["image"])
            if relative.parts != (name, relative.name):
                raise ValueError(f"Invalid indexed image path: {relative}")
            with Image.open(directory / relative) as image:
                gray = image.convert("L").resize((size, size), Image.Resampling.BOX)
                pixels.append(np.asarray(gray, dtype=np.float32))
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


class RunOutput:
    def __init__(self, directory):
        self.directory = directory
        self.history = directory / "training.jsonl"
        self.history.touch(exist_ok=False)
        self.accuracy, self.loss = {}, {}

    def write_json(self, filename, value):
        pending = self.directory / f".{filename}.tmp"
        pending.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        pending.replace(self.directory / filename)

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
        self.write_json("acc_data.json", self.accuracy)
        self.write_json("loss_data.json", self.loss)
        print(f"Epoch {epoch:03d}  acc={accuracy:.4f}  loss={loss:.4f}  "
              f"val_acc={val_accuracy:.4f}  val_loss={val_loss:.4f}", flush=True)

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

    def write_predictions(self, dataset, probabilities):
        predicted = probabilities.argmax(axis=1)
        rows = []
        for i in np.flatnonzero(dataset.validation):
            item = dataset.records[i]
            label = dataset.labels[dataset.classes[predicted[i]]]
            rows.append({
                "sample_id": f"{item['domain']}:{item['image']}",
                "image": f"data/images/{item['domain']}/{item['image']}",
                "raw_file": item["raw_file"],
                "raw_sample_index": int(item["sample_index"]),
                "predicted_class": label["class_name"],
                "predicted_fault_type": label["fault_type"],
                "predicted_direction": label["direction"],
                "is_fault": label["is_fault"],
                "confidence": float(probabilities[i, predicted[i]]),
                "true_class": dataset.classes[dataset.truth[i]],
                "correct": bool(predicted[i] == dataset.truth[i]),
            })
        with (self.directory / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        faults = [row for row in rows if row["is_fault"] is True]
        with (self.directory / "fault_records.jsonl").open("w", encoding="utf-8") as handle:
            for row in faults:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        classes = {name: i for i, name in enumerate(dataset.classes)}
        truth = dataset.truth[dataset.validation]
        predicted = predicted[dataset.validation]
        self.write_json("class_indices.json", classes)
        self.write_json("diagnosis_summary.json", {
            "sample_count": len(rows),
            "predicted_fault_count": len(faults),
            "accuracy": accuracy_score(truth, predicted),
            "f1_macro": f1_score(truth, predicted, average="macro", zero_division=0),
            "recall_macro": recall_score(truth, predicted, average="macro", zero_division=0),
            "class_indices": classes,
            "raw_waveforms_included": False,
        })


def run_training(name, size, train):
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=f"Train {name} on the shared Maoming images")
    parser.add_argument("--data-dir", type=Path, default=folder.parent / "diagnose/data/images/maoming")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    dataset = load_dataset(args.data_dir.resolve(), size)
    if args.output is None:
        output_root = folder / "outputs"
        output_root.mkdir(exist_ok=True)
        directory = Path(mkdtemp(prefix="maoming-", dir=output_root))
    else:
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=True)
    try:
        output = RunOutput(directory)
    except FileExistsError:
        parser.error(f"output already contains a training run: {directory}")
    output.write_json("run_config.json", {
        "algorithm": name,
        "data_dir": str(args.data_dir.resolve()),
        "image_size": size,
        "classes": dataset.classes,
        "training_samples": int(dataset.training.sum()),
        "validation_samples": int(dataset.validation.sum()),
        "epochs": args.epochs,
        "seed": args.seed,
    })
    print(f"[run] {name}; {dataset.training.sum()} train, {dataset.validation.sum()} validation; {directory}", flush=True)
    probabilities = train(dataset, args.epochs, args.seed, output)
    output.write_predictions(dataset, probabilities)
    print(f"[done] {directory}", flush=True)
