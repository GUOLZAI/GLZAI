"""Mini-batch training for classifiers and sequence models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

from .models import (
    ConvolutionalNeuralNetwork,
    LongShortTermMemory,
    MultiLayerPerceptron,
    SimpleTransformer,
)


def _loader(x, y, batch_size: int, shuffle: bool) -> DataLoader:
    if not torch.is_tensor(x):
        x = torch.as_tensor(x, dtype=torch.float32)
    if not torch.is_tensor(y):
        y = torch.as_tensor(y)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def train_classifier(
    x_train,
    y_train,
    x_val,
    y_val,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    checkpoint: Path | None = None,
) -> tuple[nn.Module, dict]:
    model = MultiLayerPerceptron(
        input_size=x_train.shape[1],
        output_size=int(len(np.unique(y_train))),
    ).to(device)
    train_loader = _loader(x_train, np.asarray(y_train, dtype=np.int64), batch_size, True)
    val_x = torch.as_tensor(x_val, dtype=torch.float32).to(device)
    val_y = np.asarray(y_val)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    history = {"train_loss": [], "val_loss": [], "accuracy": [], "learning_rate": []}

    for _ in range(epochs):
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            val_loss = criterion(logits, torch.as_tensor(val_y, dtype=torch.long).to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            acc = float(accuracy_score(val_y, preds))
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(float(val_loss.item()))
        history["accuracy"].append(acc)
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step(val_loss)

    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    return model, history


def train_cnn(
    x_train,
    y_train,
    x_val,
    y_val,
    device: torch.device,
    epochs: int = 6,
    batch_size: int = 64,
) -> dict:
    model = ConvolutionalNeuralNetwork(num_classes=int(y_train.max().item()) + 1).to(device)
    loader = _loader(x_train.float(), y_train.long(), batch_size, True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        preds = model(x_val.float().to(device)).argmax(dim=1).cpu().numpy()
    return {"accuracy": float(accuracy_score(y_val.numpy(), preds))}


def _train_regressor(model, x_train, y_train, x_val, y_val, device, epochs, batch_size):
    model = model.to(device)
    loader = _loader(x_train, y_train, batch_size, True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).float()
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.as_tensor(x_val, dtype=torch.float32).to(device)).cpu().numpy()
    return float(mean_squared_error(y_val, preds))


def train_sequence_models(x_train, y_train, x_val, y_val, device, epochs: int = 8) -> dict:
    lstm_mse = _train_regressor(
        LongShortTermMemory(), x_train, y_train, x_val, y_val, device, epochs, 64
    )
    transformer_mse = _train_regressor(
        SimpleTransformer(), x_train, y_train, x_val, y_val, device, epochs, 64
    )
    return {"lstm_mse": lstm_mse, "transformer_mse": transformer_mse}
