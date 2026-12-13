"""Run the full experiment suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from .data import ResearchData
from .evolve import GeneticOptimizer
from .rl import train_dqn
from .runtime import Logger, resolve_device, set_seed
from .train import train_classifier, train_cnn, train_sequence_models
from .viz import save_report


def main() -> None:
    parser = argparse.ArgumentParser(description="果篮子研究实验室")
    parser.add_argument("--out", default="artifacts", help="输出目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = resolve_device()
    logger = Logger(out / "run.log")
    logger.log(f"device={device}")

    data = ResearchData()

    logger.log("1/5 MLP 分类")
    x_train, x_test, y_train, y_test = data.generate_classification(seed=args.seed)
    model, history = train_classifier(
        x_train,
        y_train,
        x_test,
        y_test,
        device,
        epochs=args.epochs,
        checkpoint=out / "mlp.pt",
    )
    model.eval()
    with torch.no_grad():
        preds = model(torch.as_tensor(x_test, dtype=torch.float32).to(device)).argmax(1).cpu().numpy()
    mlp_acc = float(accuracy_score(y_test, preds))
    logger.log(f"MLP accuracy={mlp_acc:.4f}")

    logger.log("2/5 CNN 图像分类")
    img_x_train, img_x_test, img_y_train, img_y_test = data.generate_image_like_data(seed=args.seed)
    cnn = train_cnn(img_x_train, img_y_train, img_x_test, img_y_test, device)
    logger.log(f"CNN accuracy={cnn['accuracy']:.4f}")

    logger.log("3/5 LSTM 与 Transformer 序列预测")
    seq_x_train, seq_x_test, seq_y_train, seq_y_test = data.generate_sequence_data(seed=args.seed)
    sequence = train_sequence_models(seq_x_train, seq_y_train, seq_x_test, seq_y_test, device)
    logger.log(
        f"LSTM mse={sequence['lstm_mse']:.4f}  Transformer mse={sequence['transformer_mse']:.4f}"
    )

    logger.log("4/5 遗传算法")
    genetic = GeneticOptimizer(seed=args.seed)
    genetic_history = genetic.evolve(generations=40)
    logger.log(f"Genetic best={max(genetic_history):.2f}")

    logger.log("5/5 DQN")
    dqn = train_dqn(device, seed=args.seed)
    logger.log(f"DQN mean last 10={dqn['mean_last']:.2f}  best={dqn['best']:.2f}")

    digits = data.load_digits_dataset(seed=args.seed)
    forest = RandomForestClassifier(n_estimators=200, random_state=args.seed)
    forest.fit(digits[0], digits[2])
    forest_acc = float(forest.score(digits[1], digits[3]))
    logger.log(f"Random forest digits accuracy={forest_acc:.4f}")

    save_report(
        out / "report.png",
        history,
        y_test,
        preds,
        genetic_history,
        dqn["returns"],
    )

    summary = {
        "mlp_accuracy": round(mlp_acc, 4),
        "cnn_accuracy": round(cnn["accuracy"], 4),
        "lstm_mse": round(sequence["lstm_mse"], 4),
        "transformer_mse": round(sequence["transformer_mse"], 4),
        "genetic_best": round(float(max(genetic_history)), 2),
        "dqn_mean_last_10": round(dqn["mean_last"], 2),
        "dqn_best": round(dqn["best"], 2),
        "random_forest_digits_accuracy": round(forest_acc, 4),
        "device": str(device),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.log("done")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
