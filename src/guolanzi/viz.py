"""Save training curves without opening a window."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_report(
    path: Path,
    history: dict,
    y_true,
    y_pred,
    genetic_history: list[float],
    dqn_returns: list[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].plot(history["train_loss"], label="Train", color="#1f4e79")
    axes[0, 0].plot(history["val_loss"], label="Validation", color="#c46b4a")
    axes[0, 0].set_title("MLP loss")
    axes[0, 0].legend()

    axes[0, 1].plot(history["accuracy"], color="#2f6f4e")
    axes[0, 1].set_title("MLP validation accuracy")

    matrix = confusion_matrix(y_true, y_pred)
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=axes[0, 2], cbar=False)
    axes[0, 2].set_title("MLP confusion matrix")

    axes[1, 0].plot(history["learning_rate"], color="#6b4c9a")
    axes[1, 0].set_title("Learning rate")

    axes[1, 1].plot(genetic_history, color="#b8860b")
    axes[1, 1].set_title("Genetic optimizer best fitness")

    axes[1, 2].plot(dqn_returns, color="#3d6b8c")
    if len(dqn_returns) >= 5:
        smooth = np.convolve(dqn_returns, np.ones(5) / 5, mode="valid")
        axes[1, 2].plot(range(4, 4 + len(smooth)), smooth, color="#c46b4a")
    axes[1, 2].set_title("DQN episode return")

    fig.suptitle("果篮子研究实验室", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
