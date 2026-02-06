import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from tqdm import tqdm


def load_classes(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_model(model_path: str, num_classes: int):
    model = mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def preprocess(image_path: str, image_size: int):
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(image_path).convert("RGB")
    return image, transform(image).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description="Split dataset by predicted YES/NO for each class")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--classes-path", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    class_info = load_classes(args.classes_path)
    classes = class_info["classes"]
    normal_classes = class_info.get("normal_classes", [])
    other_classes = class_info.get("other_classes", [])

    model, checkpoint = load_model(args.model_path, num_classes=len(classes))
    image_size = checkpoint.get("image_size", 224)

    device = torch.device(args.device)
    model.to(device)

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    for class_name in classes:
        (output_root / class_name / "yes").mkdir(parents=True, exist_ok=True)
        (output_root / class_name / "no").mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_root)
    all_images = []
    all_labels = []
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    for class_name in classes:
        class_dir = data_root / class_name
        if not class_dir.is_dir():
            continue
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                all_images.append(str(img_path))
                all_labels.append(class_to_idx[class_name])

    print(f"Found {len(all_images)} images across {len(classes)} classes")

    def process_batch(batch_paths):
        batch_tensors = []
        for path in batch_paths:
            _, tensor = preprocess(path, image_size)
            batch_tensors.append(tensor)
        batch_tensor = torch.cat(batch_tensors, dim=0).to(device)

        with torch.no_grad():
            logits = model(batch_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        return probs

    batch_size = args.batch_size
    for i in tqdm(range(0, len(all_images), batch_size), desc="Processing batches"):
        batch_paths = all_images[i : i + batch_size]
        batch_probs = process_batch(batch_paths)

        for path, probs in zip(batch_paths, batch_probs):
            src_path = Path(path)
            class_name = src_path.parent.name
            class_idx = class_to_idx[class_name]

            for cls_idx, cls_name in enumerate(classes):
                prob = probs[cls_idx]
                yes_no = "yes" if prob >= args.threshold else "no"
                dst_dir = output_root / cls_name / yes_no
                dst_path = dst_dir / src_path.name

                if not dst_path.exists():
                    shutil.copy2(src_path, dst_path)

    summary = {
        "threshold": args.threshold,
        "total_images": len(all_images),
        "classes": classes,
        "output_dir": str(output_root),
    }

    with open(output_root / "split_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Split complete. Results saved to: {output_root}")
    print(f"Summary saved to: {output_root / 'split_summary.json'}")


if __name__ == "__main__":
    main()
