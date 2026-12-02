"""Publish portable model bundles and diagnosis results under a job's output directory."""

import argparse
import csv
import fcntl
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score


MODEL_FILES = {
    "diagnose": "model.h5",
    "boost": "model.joblib",
    "linear": "model.joblib",
    "tinycnn": "model.h5",
}


def load_labels(path):
    return {
        label["class_name"]: label
        for label in json.loads(path.read_text(encoding="utf-8"))
    }


def load_image(path, size, color="L", resample=Image.Resampling.BOX):
    with Image.open(path) as image:
        pixels = image.convert(color).resize((size, size), resample)
        return np.asarray(pixels, dtype=np.float32)


def output_directory(path):
    directory = path.resolve() if path is not None else Path(__file__).resolve().parent / "outputs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(directory, filename, value):
    pending = directory / f".{filename}.tmp"
    pending.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pending.replace(directory / filename)


def append_log(directory, message):
    with (directory / "live.log").open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def start_training_output(directory):
    for filename in ("training.jsonl", "live.log"):
        (directory / filename).write_text("", encoding="utf-8")
    for filename in ("acc_data.json", "loss_data.json"):
        write_json(directory, filename, {})


@contextmanager
def output_lock(directory, *, read_only=False):
    lock = directory / ".job.lock"
    try:
        handle = lock.open("r" if read_only else "a")
    except FileNotFoundError:
        if not read_only:
            raise
        yield  # Legacy model folders have no lock file.
        return
    with handle:
        try:
            mode = fcntl.LOCK_SH if read_only else fcntl.LOCK_EX
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another job is using {directory}") from None
        yield


@contextmanager
def staged_artifacts(output, *names):
    with TemporaryDirectory(dir=output, prefix=".artifacts-") as temporary:
        staging = Path(temporary) / "new"
        previous = Path(temporary) / "previous"
        staging.mkdir()
        previous.mkdir()
        yield staging
        for name in names:
            if not (staging / name).is_dir():
                raise ValueError(f"Missing staged artifact: {name}")
        installed = []
        try:
            for name in names:
                destination = output / name
                if destination.exists():
                    destination.rename(previous / name)
                (staging / name).rename(destination)
                installed.append(name)
        except BaseException:
            for name in reversed(installed):
                (output / name).rename(staging / name)
            for backup in previous.iterdir():
                backup.rename(output / backup.name)
            raise


def publish_model(output, algorithm, classes, labels, save):
    model_file = MODEL_FILES[algorithm]
    bundle = output / "model"
    bundle.mkdir()
    save(bundle / model_file)
    write_json(bundle, "class_indices.json", {name: i for i, name in enumerate(classes)})
    write_json(bundle, "class_labels.json", [labels[name] for name in classes])
    write_json(bundle, "manifest.json", {
        "schema_version": 1,
        "algorithm": algorithm,
        "model_file": model_file,
        "class_indices_file": "class_indices.json",
        "class_labels_file": "class_labels.json",
    })
    return bundle / model_file


def prediction_row(record, scores, classes, labels, true_index=None):
    predicted = int(scores.argmax())
    label = labels[classes[predicted]]
    row = {
        **record,
        "predicted_class": label["class_name"],
        "predicted_fault_type": label["fault_type"],
        "predicted_direction": label["direction"],
        "is_fault": label["is_fault"],
        "confidence": float(scores[predicted]),
    }
    if true_index is not None:
        row.update(true_class=classes[true_index], correct=predicted == int(true_index))
    return row


def write_predictions(output, records, probabilities, classes, labels, *, algorithm, split, truth=None):
    if probabilities.shape != (len(records), len(classes)) or not np.isfinite(probabilities).all():
        raise ValueError("Model output does not match the images and class indices")
    predicted = probabilities.argmax(axis=1)
    rows = [
        prediction_row(record, probabilities[i], classes, labels, truth[i] if truth is not None else None)
        for i, record in enumerate(records)
    ]
    faults = [row for row in rows if row["is_fault"] is True]
    summary = {
        "algorithm": algorithm,
        "split": split,
        "sample_count": len(rows),
        "predicted_fault_count": len(faults),
        "class_indices": {name: i for i, name in enumerate(classes)},
        "raw_waveforms_included": False,
    }
    if truth is not None:
        summary.update({
            "accuracy": accuracy_score(truth, predicted),
            "f1_macro": f1_score(truth, predicted, average="macro", zero_division=0),
            "recall_macro": recall_score(truth, predicted, average="macro", zero_division=0),
        })
    directory = output / "diagnosis"
    directory.mkdir()
    with (directory / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (directory / "fault_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in faults:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(directory, "diagnosis_summary.json", summary)


def load_test_images(directory, size, indices, *, labeled):
    paths = sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() == ".png")
    if not paths:
        raise ValueError(f"no PNG test images found under {directory}")
    relative_paths = [path.relative_to(directory) for path in paths]
    truth = None
    if labeled:
        if any(len(path.parts) < 2 or path.parts[0] not in indices for path in relative_paths):
            raise ValueError("labeled images must be in subdirectories named after a model class")
        truth = np.asarray([indices[path.parts[0]] for path in relative_paths])
    records = [
        {
            "sample_id": f"{directory.name}:{path.as_posix()}",
            "image": path.as_posix(),
            "raw_file": None,
            "raw_sample_index": None,
        }
        for path in relative_paths
    ]
    pixels = np.asarray([load_image(path, size) for path in paths]) / 255.0
    return pixels, records, truth


def run_prediction(name, size, load_predictor, load_validation):
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=f"Diagnose validation or test images with a trained {name} model")
    parser.add_argument("--model", type=Path,
                        default=folder / "outputs/model",
                        help="Model bundle directory or saved model file")
    parser.add_argument("--data-dir", type=Path,
                        help="PNG test images (default: the bundled Maoming validation split)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--labeled", action="store_true", help="Read true classes from subdirectory names")
    parser.add_argument("--stream", action="store_true", help="Emit one @monitor JSON record per image")
    args = parser.parse_args()
    output = output_directory(args.output)
    model_path = args.model.resolve()
    model_root = model_path.parent if model_path.suffix in (".h5", ".joblib") else model_path
    if model_root.name == "model":
        model_root = model_root.parent
    with ExitStack() as locks:
        locks.enter_context(output_lock(output))
        if model_root != output:
            locks.enter_context(output_lock(model_root, read_only=True))
        if model_path.is_dir():
            nested = model_path / "model"
            model_path = (nested if nested.is_dir() else model_path) / MODEL_FILES[name]
        indices_path = model_path.with_name("class_indices.json")
        if not model_path.is_file() or not indices_path.is_file():
            parser.error("provide a saved model with class_indices.json in the same directory")
        manifest_path = model_path.with_name("manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("algorithm") != name or manifest.get("model_file") != model_path.name:
                parser.error(f"model bundle does not match {name}: {manifest_path}")
        indices = json.loads(indices_path.read_text(encoding="utf-8"))
        classes = sorted(indices, key=indices.__getitem__)
        if not classes or [indices[cls] for cls in classes] != list(range(len(classes))):
            parser.error("class_indices.json must contain consecutive indices starting at 0")
        labels_path = model_path.with_name("class_labels.json")
        if not labels_path.is_file():
            labels_path = folder / "data/images/maoming_labels.json"
        labels = load_labels(labels_path)
        if not set(classes) <= labels.keys():
            parser.error(f"missing model classes in {labels_path}")

        try:
            if args.data_dir is None:
                directory = folder / "data/images/maoming"
                split = "validation"
                pixels, records, truth = load_validation(directory, size, indices)
            else:
                directory = args.data_dir.resolve()
                split = "test"
                pixels, records, truth = load_test_images(directory, size, indices, labeled=args.labeled)
        except ValueError as error:
            parser.error(str(error))
        predict = load_predictor(model_path)
        if args.stream:
            total = len(records)
            print("@monitor " + json.dumps({"type": "start", "total": total}), flush=True)
            probabilities = []
            for index, record in enumerate(records):
                scores = predict(pixels[index:index + 1])
                if scores.shape != (1, len(classes)) or not np.isfinite(scores).all():
                    raise ValueError("Model output does not match the image and class indices")
                probabilities.append(scores[0])
                row = prediction_row(record, scores[0], classes, labels,
                                     truth[index] if truth is not None else None)
                event = {"type": "sample", "index": index + 1, "total": total, "record": row}
                print("@monitor " + json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
            probabilities = np.asarray(probabilities)
        else:
            probabilities = predict(pixels)
        with staged_artifacts(output, "diagnosis") as staged:
            write_predictions(staged, records, probabilities, classes, labels,
                              algorithm=name, split=split, truth=truth)
            write_json(staged / "diagnosis", "run_config.json", {
                "algorithm": name,
                "mode": split,
                "model_path": str(model_path),
                "data_dir": str(directory),
                "labeled": truth is not None,
            })
        print(f"[done] {len(records)} images; {output / 'diagnosis'}", flush=True)
