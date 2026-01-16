# train_model.py - PyTorch training script using CIFAR-10

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# torchvision is required for CIFAR-10
from torchvision import datasets, transforms


NUM_CLASSES = 10
IMAGE_SHAPE = (3, 32, 32)


class CifarNet(nn.Module):
    """A small CNN for CIFAR-10 (3x32x32 -> 10 classes)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)   # 32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 32x32
        self.pool = nn.MaxPool2d(2, 2)                            # 16x16
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # 16x16
        self.pool2 = nn.MaxPool2d(2, 2)                           # 8x8

        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool2(F.relu(self.conv3(x)))
        x = torch.flatten(x, 1)  # (N, 128*8*8)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


@dataclass
class TrainConfig:
    data_dir: str = "./data"
    batch_size: int = 256
    num_epochs: int = 2
    learning_rate: float = 0.01
    momentum: float = 0.9
    num_workers: int = 2
    device: Optional[str] = None  # e.g. "cpu", "cuda", "mps" - mps is for mac os


def _default_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_cifar10_train_loader(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
    download: bool = True,
) -> DataLoader:
    """
    Create a CIFAR-10 training DataLoader.
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ]
    )
    train_set = datasets.CIFAR10(root=data_dir, train=True, download=download, transform=transform)
    return DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)


def train_model(
    model: Optional[nn.Module] = None,
    data_loader: Optional[DataLoader] = None,
    *,
    config: Optional[TrainConfig] = None,
) -> nn.Module:
    """
    Train a CIFAR-10 model.

    - If `data_loader` is None, this function builds a CIFAR-10 train loader (and downloads the dataset by default).
    - `model` is trained in-place and returned.

    Tip for tests: pass a small synthetic DataLoader to avoid network/disk dependency.
    """
    cfg = config or TrainConfig()
    device = _default_device(cfg.device)

    if model is None:
        model = CifarNet()

    if data_loader is None:
        data_loader = make_cifar10_train_loader(
            data_dir=cfg.data_dir,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            download=True,
        )

    model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum)

    for _epoch in range(cfg.num_epochs):
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass, compute outputs and loss
            logits = model(images) # model's predictions for this batch
            loss = criterion(logits, labels) # compute loss against true labels

            # Backward pass, compute gradients
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"Epoch {_epoch+1}/{cfg.num_epochs}, Loss: {loss.item():.4f}")

    return model


if __name__ == "__main__":
    trained = train_model()
    print("Training completed.")
