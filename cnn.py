"""
Pipeline completo para treinamento de CNN com:
- Regularização (Dropout, L2, BatchNorm, Data Augmentation)
- Early Stopping
- Grid Search manual
- Boas práticas de engenharia

Domínio exemplo: classificação de imagens médicas simplificada (MNIST)

Autor: Prof. Mozart Hasse (adaptado)
"""

from typing import Dict, List, Tuple
import itertools

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from cnnmodel import CNNModel
from config import DEVICE, TrainingConfig
from earlystop import EarlyStopping


def get_dataloaders(batch_size: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Retorna loaders de treino/validação/teste com data augmentation.
    """

    train_transform = transforms.Compose([
        transforms.RandomRotation(10),  # augmentation
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=test_transform)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, val_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()

    accuracy = correct / len(loader.dataset)
    return total_loss / len(loader), accuracy


# ==============================
# LOOP PRINCIPAL
# ==============================

def train_model(config: TrainingConfig) -> Dict:
    train_loader, val_loader, test_loader = get_dataloaders(config.batch_size)

    model = CNNModel(config.dropout_rate).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay  # L2 regularization
    )

    early_stopper = EarlyStopping(config.patience)

    for epoch in range(config.num_epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if early_stopper.step(val_loss, model):
            print("⛔ Early stopping triggered")
            break

    model.load_state_dict(early_stopper.best_model)

    _, test_acc = evaluate(model, test_loader, criterion)

    return {
        "config": config,
        "test_acc": test_acc
    }


# ==============================
# GRID SEARCH
# ==============================

def grid_search():
    param_grid = {
        "batch_size": [32, 64],
        "learning_rate": [1e-3, 5e-4],
        "dropout_rate": [0.3, 0.5],
        "weight_decay": [0.0, 1e-4]
    }

    keys = param_grid.keys()
    values = param_grid.values()

    experiments = list(itertools.product(*values))

    best_result = None

    for exp in experiments:
        config = TrainingConfig(**dict(zip(keys, exp)))

        print("\n=================================")
        print(f"Running config: {config}")
        print("=================================")

        result = train_model(config)

        print(f"Test Accuracy: {result['test_acc']:.4f}")

        if best_result is None or result["test_acc"] > best_result["test_acc"]:
            best_result = result

    print("\n🏆 BEST CONFIG:")
    print(best_result["config"])
    print(f"Accuracy: {best_result['test_acc']:.4f}")


# ==============================
# MAIN
# ==============================

if __name__ == "__main__":
    grid_search()