"""Train the completed single-digit and two-digit coursework models."""

import argparse
import gzip
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATA_DIR = Path(__file__).resolve().parent / "Datasets"
MODELS = ("single-mlp", "single-cnn", "paired-mlp", "paired-cnn")


class ArrayUnpickler(pickle.Unpickler):
    """Read the legacy NumPy data files supplied with the coursework."""

    def find_class(self, module, name):
        if (module, name) in {
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected object in digit data: {module}.{name}")


def read_arrays(path):
    with gzip.open(path, "rb") as stream:
        return ArrayUnpickler(stream, encoding="latin1").load()


def load_splits(data_dir, paired, seed):
    if not paired:
        return read_arrays(data_dir / "mnist.pkl.gz")

    x_train = read_arrays(data_dir / "train_multi_digit_mini.pkl.gz")
    x_test = read_arrays(data_dir / "test_multi_digit_mini.pkl.gz")
    y_train = np.loadtxt(data_dir / "train_labels_mini.txt.gz").T.astype(np.int64)
    y_test = np.loadtxt(data_dir / "test_labels_mini.txt.gz").T.astype(np.int64)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.1, random_state=seed, stratify=y_train[:, 0]
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def make_loader(split, shape, heads, batch_size, seed, shuffle, limit):
    x, y = split
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if limit and limit < len(x):
        indices = np.random.default_rng(seed).choice(len(x), limit, replace=False)
        x, y = x[indices], y[indices]
    x = x.reshape(-1, 1, *shape)
    y = y.reshape(-1, heads)
    data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def make_model(shape, heads, convolutional):
    height, width = shape
    if convolutional:
        features = [
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * (height // 2) * (width // 2), 64),
            nn.ReLU(),
        ]
    else:
        features = [nn.Flatten(), nn.Linear(height * width, 128), nn.ReLU()]
    return nn.Sequential(*features, nn.Linear(128 if not convolutional else 64, heads * 10),
                         nn.Unflatten(1, (heads, 10)))


def run_epoch(loader, model, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0
    loss_sum = 0.0
    digit_correct = 0
    image_correct = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            logits = model(images)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            correct = logits.detach().argmax(dim=2) == labels
            total += len(images)
            loss_sum += loss.item() * len(images)
            digit_correct += correct.sum().item()
            image_correct += correct.all(dim=1).sum().item()

    return loss_sum / total, digit_correct / (total * labels.shape[1]), image_correct / total


def describe_metrics(label, metrics):
    loss, digit_accuracy, image_accuracy = metrics
    print(f"{label:12} loss={loss:.4f}  per-digit={digit_accuracy:.2%}  whole-image={image_accuracy:.2%}")


def main(default_model="single-mlp"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=default_model)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Use at most this many images in each split")
    parser.add_argument("--seed", type=int, default=12321)
    parser.add_argument("--checkpoint", type=Path, help="Optional path for the trained weights")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("epochs, batch size and limit must be positive")

    torch.manual_seed(args.seed)
    paired = args.model.startswith("paired")
    shape = (42, 28) if paired else (28, 28)
    heads = 2 if paired else 1
    splits = load_splits(args.data_dir, paired, args.seed)
    train, dev, test = (
        make_loader(split, shape, heads, args.batch_size, args.seed + i, i == 0, args.limit)
        for i, split in enumerate(splits)
    )
    model = make_model(shape, heads, args.model.endswith("cnn"))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(f"{args.model} | train={len(train.dataset):,}, validation={len(dev.dataset):,}, test={len(test.dataset):,}")
    for epoch in range(1, args.epochs + 1):
        describe_metrics(f"Train {epoch}", run_epoch(train, model, optimizer))
        describe_metrics(f"Validation {epoch}", run_epoch(dev, model))
    describe_metrics("Test", run_epoch(test, model))
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)


if __name__ == "__main__":
    main()
