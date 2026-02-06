import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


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


def compute_gradcam(model, image_tensor, class_idx):
    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output)

    def backward_hook(_, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer = model.features[-1]
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    logits = model(image_tensor)
    score = logits[:, class_idx].sum()

    model.zero_grad(set_to_none=True)
    score.backward(retain_graph=True)

    forward_handle.remove()
    backward_handle.remove()

    activation = activations[0]
    gradient = gradients[0]

    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activation).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-6)
    cam = cam.squeeze().detach().cpu().numpy()
    return cam


def overlay_cam(image: Image.Image, cam: np.ndarray):
    cam_image = Image.fromarray(np.uint8(cam * 255), mode="L")
    cam_image = cam_image.resize(image.size, Image.BILINEAR)
    cam_array = np.array(cam_image)

    heatmap = np.stack([cam_array, np.zeros_like(cam_array), 255 - cam_array], axis=-1)
    heatmap = Image.fromarray(heatmap.astype(np.uint8), mode="RGB")

    overlay = Image.blend(image, heatmap, alpha=0.4)
    return overlay, heatmap


def format_predictions(classes, probabilities, threshold, normal_classes, other_classes):
    results = []
    for class_name, prob in zip(classes, probabilities):
        results.append(
            {
                "class": class_name,
                "probability": float(prob),
                "yes": bool(prob >= threshold),
                "group": "normal"
                if class_name in normal_classes
                else "other"
                if class_name in other_classes
                else "disease",
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Predict + Grad-CAM for Gastrovision")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--classes-path", required=True)
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normal-classes-file")
    parser.add_argument("--other-classes-file")
    args = parser.parse_args()

    class_info = load_classes(args.classes_path)
    classes = class_info["classes"]
    normal_classes = class_info.get("normal_classes") or DEFAULT_NORMAL_CLASSES
    other_classes = class_info.get("other_classes") or DEFAULT_OTHER_CLASSES

    if args.normal_classes_file:
        with open(args.normal_classes_file, "r", encoding="utf-8") as file:
            normal_classes = [line.strip() for line in file if line.strip()]
    if args.other_classes_file:
        with open(args.other_classes_file, "r", encoding="utf-8") as file:
            other_classes = [line.strip() for line in file if line.strip()]

    model, checkpoint = load_model(args.model_path, num_classes=len(classes))
    image_size = checkpoint.get("image_size", 224)
    image, input_tensor = preprocess(args.image_path, image_size)

    device = torch.device(args.device)
    model.to(device)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_idx = int(np.argmax(probs))
    top_class = classes[top_idx]
    top_prob = float(probs[top_idx])

    cam = compute_gradcam(model, input_tensor, top_idx)
    overlay, heatmap = overlay_cam(image, cam)

    os.makedirs(args.output_dir, exist_ok=True)
    overlay_path = os.path.join(args.output_dir, "gradcam_overlay.jpg")
    heatmap_path = os.path.join(args.output_dir, "gradcam_heatmap.jpg")
    overlay.save(overlay_path)
    heatmap.save(heatmap_path)

    predictions = format_predictions(classes, probs, args.threshold, normal_classes, other_classes)

    result = {
        "image": args.image_path,
        "top_class": top_class,
        "top_probability": top_prob,
        "is_normal": top_class in normal_classes,
        "predictions": predictions,
        "gradcam_overlay": overlay_path,
        "gradcam_heatmap": heatmap_path,
    }

    output_path = os.path.join(args.output_dir, "prediction.json")
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
