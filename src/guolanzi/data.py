"""Dataset builders carried over from the earlier demo, with fixed shapes."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits, make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class ResearchData:
    def generate_classification(
        self,
        n_samples: int = 4000,
        n_features: int = 30,
        n_classes: int = 5,
        seed: int = 42,
    ):
        features, labels = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=20,
            n_redundant=5,
            n_classes=n_classes,
            random_state=seed,
        )
        features = StandardScaler().fit_transform(features)
        return train_test_split(
            features, labels, test_size=0.25, random_state=seed, stratify=labels
        )

    def generate_regression(self, n_samples: int = 2000, n_features: int = 25, seed: int = 42):
        features, target = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=0.2,
            random_state=seed,
        )
        features = StandardScaler().fit_transform(features)
        target = target.reshape(-1, 1)
        return train_test_split(features, target, test_size=0.25, random_state=seed)

    def generate_sequence_data(
        self,
        num_samples: int = 1200,
        seq_length: int = 48,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        sequences, targets = [], []
        base = np.linspace(0, 20, seq_length)
        for _ in range(num_samples):
            phase = rng.uniform(0, 2 * np.pi)
            seq = (
                np.sin(base + phase)
                + 0.3 * np.cos(base * 2 + phase)
                + rng.normal(0, 0.15, seq_length)
            )
            sequences.append(seq[:-1].reshape(-1, 1))
            targets.append(seq[-1])
        features = np.asarray(sequences, dtype=np.float32)
        labels = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
        return train_test_split(features, labels, test_size=0.2, random_state=seed)

    def generate_image_like_data(self, num_samples: int = 800, seed: int = 42):
        """Toy images whose class is encoded by a bright band, so a CNN can learn."""
        rng = np.random.default_rng(seed)
        images = rng.normal(0.15, 0.05, size=(num_samples, 1, 28, 28)).astype(np.float32)
        labels = rng.integers(0, 10, size=num_samples)
        for index, label in enumerate(labels):
            row = int(label) * 2
            images[index, 0, row : row + 2, :] += 0.8
            images[index, 0, :, row : row + 2] += 0.35
        images = np.clip(images, 0.0, 1.0)
        split = train_test_split(images, labels, test_size=0.2, random_state=seed, stratify=labels)
        x_train, x_test, y_train, y_test = split
        return (
            torch.from_numpy(x_train),
            torch.from_numpy(x_test),
            torch.from_numpy(y_train.astype(np.int64)),
            torch.from_numpy(y_test.astype(np.int64)),
        )

    def load_digits_dataset(self, seed: int = 42):
        digits = load_digits()
        features = StandardScaler().fit_transform(digits.data)
        return train_test_split(
            features, digits.target, test_size=0.3, random_state=seed, stratify=digits.target
        )
