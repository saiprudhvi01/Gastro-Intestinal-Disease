import argparse
import json
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

DEFAULT_NORMAL_CLASSES = [
    "Cecum",
    "Duodenal bulb",
    "Gastroesophageal_junction_normal z-line",
    "Ileocecal valve",
    "Normal esophagus",
    "Normal mucosa and vascular pattern in the large bowel",
    "Normal stomach",
    "Pylorus",
    "Retroflex rectum",
    "Small bowel_terminal ileum",
]

DEFAULT_OTHER_CLASSES = [
    "Accessory tools",
]


@dataclass
class SplitIndices:
    train: list
    val: list
    test: list


class TransformSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        if self.transform:
            image = self.transform(image)
        return image, label


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_class_list(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as file:
        classes = [line.strip() for line in file if line.strip()]
    return classes


def split_indices(total, val_split, test_split, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total, generator=generator).tolist()

    test_count = int(total * test_split)
    val_count = int(total * val_split)
    train_count = total - val_count - test_count

    train_indices = indices[:train_count]
    val_indices = indices[train_count : train_count + val_count]
    test_indices = indices[train_count + val_count :]

    return SplitIndices(train=train_indices, val=val_indices, test=test_indices)


def build_model(num_classes, freeze_backbone=True):
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def accuracy(logits, targets):
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description="Train Gastrovision classifier")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--freeze-backbone", action="store_true", default=True)
    parser.add_argument("--unfreeze-backbone", action="store_true", default=False)
    parser.add_argument("--normal-classes-file")
    parser.add_argument("--other-classes-file")
    parser.add_argument("--amp", action="store_true", default=True)
    args = parser.parse_args()

    if args.unfreeze_backbone:
        args.freeze_backbone = False

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    base_dataset = ImageFolder(args.data_root)
    classes = base_dataset.classes

    normal_classes = load_class_list(args.normal_classes_file) or DEFAULT_NORMAL_CLASSES
    other_classes = load_class_list(args.other_classes_file) or DEFAULT_OTHER_CLASSES

    class_info = {
        "classes": classes,
        "normal_classes": normal_classes,
        "other_classes": other_classes,
    }

    with open(os.path.join(args.output_dir, "classes.json"), "w", encoding="utf-8") as file:
        json.dump(class_info, file, indent=2)

    class_counts = {name: 0 for name in classes}
    for target in base_dataset.targets:
        class_counts[classes[target]] += 1

    with open(os.path.join(args.output_dir, "class_counts.json"), "w", encoding="utf-8") as file:
        json.dump(class_counts, file, indent=2)

    split = split_indices(len(base_dataset), args.val_split, args.test_split, args.seed)
    with open(os.path.join(args.output_dir, "split.json"), "w", encoding="utf-8") as file:
        json.dump(split.__dict__, file, indent=2)

    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(args.image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(args.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = TransformSubset(base_dataset, split.train, train_transform)
    val_dataset = TransformSubset(base_dataset, split.val, eval_transform)
    test_dataset = TransformSubset(base_dataset, split.test, eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(classes), freeze_backbone=args.freeze_backbone)
    model.to(device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_val_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        start_time = time.time()

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            epoch_acc += accuracy(logits, labels)

        epoch_loss /= max(1, len(train_loader))
        epoch_acc /= max(1, len(train_loader))

        model.eval()
        val_acc = 0.0
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                val_acc += accuracy(logits, labels)

        val_loss /= max(1, len(val_loader))
        val_acc /= max(1, len(val_loader))

        elapsed = time.time() - start_time
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "train_acc": epoch_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "seconds": elapsed,
            }
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={epoch_loss:.4f} train_acc={epoch_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "normal_classes": normal_classes,
                "other_classes": other_classes,
                "image_size": args.image_size,
            }
            torch.save(checkpoint, os.path.join(args.output_dir, "best_model.pt"))

    with open(os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    model.eval()
    test_acc = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            test_acc += accuracy(logits, labels)

    test_acc /= max(1, len(test_loader))
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
