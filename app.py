import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from flask import Flask, request, jsonify, send_file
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

app = Flask(__name__)
model = None
classes = []
normal_classes = []
other_classes = []
image_size = 224
device = None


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


@app.route("/")
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Gastrovision Disease Detection</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .upload { border: 2px dashed #ccc; padding: 20px; text-align: center; margin: 20px 0; }
            .result { margin: 20px 0; }
            .disease { color: red; font-weight: bold; }
            .normal { color: green; font-weight: bold; }
            .image-container { display: flex; gap: 20px; margin: 20px 0; }
            .image-container img { max-width: 300px; height: auto; }
            table { border-collapse: collapse; width: 100%; margin: 20px 0; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
        </style>
    </head>
    <body>
        <h1>Gastrovision Disease Detection</h1>
        <div class="upload">
            <input type="file" id="fileInput" accept="image/*">
            <button onclick="upload()">Analyze Image</button>
        </div>
        <div id="result"></div>
        
        <script>
            async function upload() {
                const fileInput = document.getElementById('fileInput');
                const file = fileInput.files[0];
                if (!file) {
                    alert('Please select an image');
                    return;
                }
                
                const formData = new FormData();
                formData.append('image', file);
                
                document.getElementById('result').innerHTML = 'Analyzing...';
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    let html = '';
                    
                    // Main prediction
                    const isNormal = data.is_normal;
                    html += `<div class="result">
                        <h2 class="${isNormal ? 'normal' : 'disease'}">
                            ${isNormal ? 'No Disease Detected' : `Disease Detected: ${data.top_class}`}
                        </h2>
                        <p>Confidence: ${(data.top_probability * 100).toFixed(1)}%</p>
                    </div>`;
                    
                    // Images
                    html += '<div class="image-container">';
                    html += `<div><h3>Original Image</h3><img src="/image/original" alt="Original"></div>`;
                    html += `<div><h3>Disease Region Highlight</h3><img src="/image/overlay" alt="Overlay"></div>`;
                    html += `<div><h3>Heatmap</h3><img src="/image/heatmap" alt="Heatmap"></div>`;
                    html += '</div>';
                    
                    // Detailed predictions table
                    html += '<h3>Detailed Predictions</h3>';
                    html += '<table><tr><th>Class</th><th>Probability</th><th>Detected</th><th>Type</th></tr>';
                    data.predictions.forEach(pred => {
                        html += `<tr>
                            <td>${pred.class}</td>
                            <td>${(pred.probability * 100).toFixed(1)}%</td>
                            <td>${pred.yes ? 'YES' : 'NO'}</td>
                            <td>${pred.group}</td>
                        </tr>`;
                    });
                    html += '</table>';
                    
                    document.getElementById('result').innerHTML = html;
                    
                } catch (error) {
                    document.getElementById('result').innerHTML = 'Error: ' + error.message;
                }
            }
        </script>
    </body>
    </html>
    """


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        file.save(tmp.name)
        image_path = tmp.name

    try:
        image, input_tensor = preprocess(image_path, image_size)
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_class = classes[top_idx]
        top_prob = float(probs[top_idx])

        cam = compute_gradcam(model, input_tensor, top_idx)
        overlay, heatmap = overlay_cam(image, cam)

        # Save images temporarily
        temp_dir = tempfile.gettempdir()
        original_path = os.path.join(temp_dir, "original.jpg")
        overlay_path = os.path.join(temp_dir, "overlay.jpg")
        heatmap_path = os.path.join(temp_dir, "heatmap.jpg")

        image.save(original_path)
        overlay.save(overlay_path)
        heatmap.save(heatmap_path)

        predictions = format_predictions(classes, probs, 0.5, normal_classes, other_classes)

        result = {
            "top_class": top_class,
            "top_probability": top_prob,
            "is_normal": top_class in normal_classes,
            "predictions": predictions,
        }

        # Store paths for serving
        app.config["temp_images"] = {
            "original": original_path,
            "overlay": overlay_path,
            "heatmap": heatmap_path,
        }

        return jsonify(result)

    finally:
        os.unlink(image_path)


@app.route("/image/<type>")
def get_image(type):
    if type not in app.config.get("temp_images", {}):
        return "Image not found", 404
    return send_file(app.config["temp_images"][type])


def main():
    parser = argparse.ArgumentParser(description="Gastrovision web interface")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--classes-path", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normal-classes-file")
    parser.add_argument("--other-classes-file")
    args = parser.parse_args()

    global model, classes, normal_classes, other_classes, image_size, device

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
    device = torch.device(args.device)
    model.to(device)

    print(f"Starting server on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
