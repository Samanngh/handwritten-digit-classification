"""Measure how occlusion augmentation changes held-out digit accuracy."""

import csv
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def mask_squares(images, widths, rng):
    masked = images.copy()
    height, width = images.shape[1:]
    for image, side in zip(masked, widths, strict=True):
        row = rng.integers(0, height - side + 1)
        column = rng.integers(0, width - side + 1)
        image[row:row + side, column:column + side] = 0
    return masked


def flatten(images):
    return images.reshape(len(images), -1)


def main():
    digits = load_digits()
    train, test, y_train, y_test = train_test_split(
        digits.images / 16.0, digits.target, test_size=0.25, stratify=digits.target, random_state=41
    )
    train_rng = np.random.default_rng(42)
    augmented = mask_squares(train, train_rng.integers(2, 5, size=len(train)), train_rng)

    labels = np.tile(y_train, 2)
    clean_model = LogisticRegression(max_iter=1000).fit(flatten(np.concatenate((train, train))), labels)
    augmented_model = LogisticRegression(max_iter=1000).fit(flatten(np.concatenate((train, augmented))), labels)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["square_width", "mask_repetitions", "test_images", "clean_training_accuracy",
                     "augmented_training_accuracy", "paired_difference_pp"])
    for width in (0, 2, 3, 4):
        scores = []
        seeds = range(61, 66) if width else (61,)
        for seed in seeds:
            masked = mask_squares(test, np.repeat(width, len(test)), np.random.default_rng(seed)) if width else test
            x_test = flatten(masked)
            scores.append((accuracy_score(y_test, clean_model.predict(x_test)),
                           accuracy_score(y_test, augmented_model.predict(x_test))))

        clean_score, augmented_score = np.mean(scores, axis=0)
        writer.writerow([width, len(seeds), len(test), f"{clean_score:.4f}", f"{augmented_score:.4f}",
                         f"{100 * (augmented_score - clean_score):+.2f}"])


if __name__ == "__main__":
    main()
