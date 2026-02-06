import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List
from datetime import datetime

import numpy as np
import torch
from flask import Flask, request, jsonify, send_file, session
from PIL import Image, ImageDraw, ImageFont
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
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.secret_key = 'gastrovision_secret_key_2024'

model = None
classes = []
normal_classes = []
other_classes = []
image_size = 224
device = None
history = []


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


def overlay_cam(image: Image.Image, cam: np.ndarray, class_name: str, confidence: float):
    cam_image = Image.fromarray(np.uint8(cam * 255), mode="L")
    cam_image = cam_image.resize(image.size, Image.BILINEAR)
    cam_array = np.array(cam_image)

    # Create colored heatmap
    heatmap = np.stack([cam_array, np.zeros_like(cam_array), 255 - cam_array], axis=-1)
    heatmap = Image.fromarray(heatmap.astype(np.uint8), mode="RGB")

    # Blend with original
    overlay = Image.blend(image, heatmap, alpha=0.4)

    # Add text overlay
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        font = ImageFont.load_default()

    # Add class name and confidence
    text = f"{class_name}: {confidence:.1%}"
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # Add semi-transparent background for text
    padding = 10
    text_bg = Image.new('RGBA', (text_width + 2*padding, text_height + 2*padding), (0, 0, 0, 128))
    overlay.paste(text_bg, (10, 10), text_bg)
    
    draw.text((10 + padding, 10 + padding), text, fill="white", font=font)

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


def get_disease_info(class_name):
    """Provide basic medical information about detected conditions"""
    disease_info = {
        "Colon polyps": "Small growths on the lining of the colon. Most are benign but some can become cancerous.",
        "Colorectal cancer": "Cancer that begins in the colon or rectum. Early detection is crucial for successful treatment.",
        "Ulcer": "Open sores that develop on the inside lining of your stomach and the upper portion of your small intestine.",
        "Esophagitis": "Inflammation that may damage tissues of the esophagus, causing pain and difficulty swallowing.",
        "Gastric polyps": "Growths that form on the lining of the stomach. Most are benign but some can become cancerous.",
        "Angiectasia": "Small vascular malformations that can cause gastrointestinal bleeding.",
        "Barretts esophagus": "Condition where the lining of the esophagus changes, increasing cancer risk.",
        "Blood in lumen": "Presence of blood in the gastrointestinal tract, may indicate various conditions.",
        "Colon diverticula": "Small bulging pouches that can form in the lining of the digestive system.",
        "Dyed-lifted-polyps": "Polyps that have been highlighted with dye for better visualization during endoscopy.",
        "Dyed-resection-margins": "Surgical boundaries that have been marked with dye to ensure complete removal.",
        "Erythema": "Redness of the skin or mucous membranes, indicating inflammation.",
        "Esophageal varices": "Enlarged veins in the esophagus that can bleed heavily.",
        "Mucosal inflammation large bowel": "Inflammation of the large intestine lining, can indicate IBD or infection.",
        "Resected polyps": "Polyps that have been surgically removed.",
        "Resection margins": "Edges of tissue removed during surgery, checked for completeness.",
    }
    return disease_info.get(class_name, "No specific information available for this condition.")


@app.route("/")
def index():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Gastrovision Disease Detection - Enhanced</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            .container { 
                max-width: 1400px; 
                margin: 0 auto; 
                background: white; 
                border-radius: 20px; 
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
                overflow: hidden;
            }
            .header { 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white; 
                padding: 30px; 
                text-align: center; 
            }
            .header h1 { font-size: 2.5em; margin-bottom: 10px; }
            .header p { font-size: 1.2em; opacity: 0.9; }
            .nav-tabs { 
                display: flex; 
                background: #f8f9fa; 
                border-bottom: 2px solid #e9ecef; 
            }
            .nav-tab { 
                flex: 1; 
                padding: 15px; 
                text-align: center; 
                cursor: pointer; 
                border: none; 
                background: none; 
                font-size: 1.1em;
                transition: all 0.3s ease;
            }
            .nav-tab.active { 
                background: white; 
                border-bottom: 3px solid #667eea; 
                color: #667eea;
                font-weight: bold;
            }
            .nav-tab:hover { background: #e9ecef; }
            .tab-content { display: none; padding: 30px; }
            .tab-content.active { display: block; }
            .upload { 
                border: 3px dashed #667eea; 
                border-radius: 15px;
                padding: 40px; 
                text-align: center; 
                margin: 30px 0; 
                background: #f8f9ff;
                transition: all 0.3s ease;
            }
            .upload:hover { border-color: #764ba2; background: #f0f2ff; }
            .upload h3 { color: #667eea; margin-bottom: 15px; }
            .upload input[type="file"] { 
                margin: 15px 0; 
                padding: 10px; 
                border: 2px solid #667eea; 
                border-radius: 8px;
                background: white;
            }
            .btn { 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                color: white; 
                border: none; 
                padding: 15px 30px; 
                border-radius: 25px; 
                cursor: pointer; 
                font-size: 1.1em;
                font-weight: bold;
                transition: all 0.3s ease;
                margin: 10px;
            }
            .btn:hover { transform: translateY(-2px); box-shadow: 0 10px 20px rgba(0,0,0,0.2); }
            .btn:disabled { opacity: 0.6; cursor: not-allowed; }
            .btn-secondary { 
                background: linear-gradient(135deg, #6c757d 0%, #495057 100%); 
            }
            .btn-success { 
                background: linear-gradient(135deg, #28a745 0%, #20c997 100%); 
            }
            .result { 
                margin: 30px 0; 
                padding: 25px; 
                border-radius: 15px; 
                background: #f8f9ff;
            }
            .disease { 
                color: #e74c3c; 
                font-weight: bold; 
                background: #ffe4e1;
                padding: 15px;
                border-radius: 10px;
                border-left: 5px solid #e74c3c;
            }
            .normal { 
                color: #27ae60; 
                font-weight: bold; 
                background: #e8f8f5;
                padding: 15px;
                border-radius: 10px;
                border-left: 5px solid #27ae60;
            }
            .confidence { 
                font-size: 1.2em; 
                margin: 15px 0; 
                color: #2c3e50;
            }
            .image-grid { 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); 
                gap: 20px; 
                margin: 30px 0; 
            }
            .image-card { 
                text-align: center; 
                background: white;
                border-radius: 15px;
                padding: 15px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                transition: transform 0.3s ease;
            }
            .image-card:hover { transform: translateY(-5px); }
            .image-card img { 
                max-width: 100%; 
                height: auto; 
                border-radius: 10px;
                margin-bottom: 10px;
            }
            .image-card h4 { color: #667eea; margin-bottom: 5px; }
            .predictions { 
                margin: 30px 0; 
            }
            .predictions h3 { color: #667eea; margin-bottom: 20px; }
            .table-container { 
                overflow-x: auto; 
                border-radius: 10px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            }
            table { 
                border-collapse: collapse; 
                width: 100%; 
                background: white;
            }
            th, td { 
                border: 1px solid #e1e8ed; 
                padding: 12px; 
                text-align: left; 
            }
            th { 
                background: #667eea; 
                color: white; 
                font-weight: bold;
            }
            tr:nth-child(even) { background: #f8f9ff; }
            .yes { color: #27ae60; font-weight: bold; }
            .no { color: #e74c3c; font-weight: bold; }
            .loading { 
                text-align: center; 
                padding: 40px; 
                color: #667eea;
            }
            .spinner { 
                border: 4px solid #f3f3f3; 
                border-top: 4px solid #667eea; 
                border-radius: 50%; 
                width: 40px; 
                height: 40px; 
                animation: spin 1s linear infinite; 
                margin: 20px auto;
            }
            @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
            .error { 
                color: #e74c3c; 
                background: #ffe4e1; 
                padding: 15px; 
                border-radius: 10px; 
                margin: 20px 0;
                border-left: 5px solid #e74c3c;
            }
            .info-box { 
                background: #e3f2fd; 
                border-left: 5px solid #2196f3; 
                padding: 15px; 
                margin: 20px 0; 
                border-radius: 5px;
            }
            .history-item { 
                background: white; 
                border: 1px solid #e1e8ed; 
                border-radius: 10px; 
                padding: 15px; 
                margin: 10px 0;
                cursor: pointer;
                transition: all 0.3s ease;
            }
            .history-item:hover { 
                box-shadow: 0 5px 15px rgba(0,0,0,0.1); 
                transform: translateY(-2px);
            }
            .history-header { 
                display: flex; 
                justify-content: space-between; 
                align-items: center;
                margin-bottom: 10px;
            }
            .stats-grid { 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
                gap: 20px; 
                margin: 20px 0;
            }
            .stat-card { 
                background: white; 
                border-radius: 10px; 
                padding: 20px; 
                text-align: center; 
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            }
            .stat-number { font-size: 2em; font-weight: bold; color: #667eea; }
            .stat-label { color: #6c757d; margin-top: 5px; }
            .threshold-control { 
                background: white; 
                padding: 20px; 
                border-radius: 10px; 
                margin: 20px 0;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            }
            .threshold-slider { 
                width: 100%; 
                margin: 10px 0; 
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🔬 Gastrovision Disease Detection - Enhanced</h1>
                <p>AI-powered gastrointestinal disease detection with advanced features</p>
            </div>
            
            <div class="nav-tabs">
                <button class="nav-tab active" onclick="showTab('analyze')">🔍 Analyze</button>
                <button class="nav-tab" onclick="showTab('history')">📊 History</button>
                <button class="nav-tab" onclick="showTab('settings')">⚙️ Settings</button>
                <button class="nav-tab" onclick="showTab('about')">ℹ️ About</button>
            </div>
            
            <div id="analyze" class="tab-content active">
                <div class="upload">
                    <h3>📤 Upload Medical Image</h3>
                    <input type="file" id="fileInput" accept="image/*">
                    <br>
                    <button class="btn" onclick="upload()" id="analyzeBtn">🔍 Analyze Image</button>
                    <button class="btn btn-secondary" onclick="clearResults()" id="clearBtn">🗑️ Clear Results</button>
                    <button class="btn btn-success" onclick="downloadReport()" id="downloadBtn" style="display:none;">📥 Download Report</button>
                </div>
                <div id="result"></div>
            </div>
            
            <div id="history" class="tab-content">
                <h3>📊 Analysis History</h3>
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="stat-number" id="totalAnalyses">0</div>
                        <div class="stat-label">Total Analyses</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-number" id="diseaseCount">0</div>
                        <div class="stat-label">Disease Detected</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-number" id="normalCount">0</div>
                        <div class="stat-label">Normal Cases</div>
                    </div>
                </div>
                <div id="historyList"></div>
            </div>
            
            <div id="settings" class="tab-content">
                <h3>⚙️ Settings</h3>
                <div class="threshold-control">
                    <h4>Detection Threshold</h4>
                    <p>Adjust the confidence threshold for disease detection</p>
                    <input type="range" class="threshold-slider" id="thresholdSlider" min="0.1" max="0.9" step="0.1" value="0.5">
                    <div>Current threshold: <span id="thresholdValue">0.5</span></div>
                </div>
                <div class="threshold-control">
                    <h4>Clear History</h4>
                    <button class="btn btn-secondary" onclick="clearHistory()">🗑️ Clear All History</button>
                </div>
            </div>
            
            <div id="about" class="tab-content">
                <h3>ℹ️ About Gastrovision</h3>
                <div class="info-box">
                    <h4>🎯 What is Gastrovision?</h4>
                    <p>Gastrovision is an AI-powered medical imaging system designed to assist healthcare professionals in detecting gastrointestinal diseases from endoscopic images.</p>
                </div>
                <div class="info-box">
                    <h4>🔬 How it works</h4>
                    <p>Our system uses a deep learning model trained on thousands of medical images to identify various gastrointestinal conditions with high accuracy.</p>
                </div>
                <div class="info-box">
                    <h4>⚠️ Medical Disclaimer</h4>
                    <p>This tool is for educational and research purposes only. Always consult with qualified healthcare professionals for medical diagnosis and treatment.</p>
                </div>
                <div class="info-box">
                    <h4>📊 Supported Conditions</h4>
                    <p>The system can detect 27 different gastrointestinal conditions including polyps, cancer, ulcers, and various inflammatory conditions.</p>
                </div>
            </div>
        </div>
        
        <script>
            let currentThreshold = 0.5;
            let analysisHistory = JSON.parse(localStorage.getItem('gastrovision_history') || '[]');
            let currentAnalysis = null;
            
            // Initialize
            document.addEventListener('DOMContentLoaded', function() {
                updateHistory();
                updateStats();
                
                // Threshold slider
                document.getElementById('thresholdSlider').addEventListener('input', function(e) {
                    currentThreshold = parseFloat(e.target.value);
                    document.getElementById('thresholdValue').textContent = currentThreshold;
                });
            });
            
            function showTab(tabName) {
                // Hide all tabs
                document.querySelectorAll('.tab-content').forEach(tab => {
                    tab.classList.remove('active');
                });
                document.querySelectorAll('.nav-tab').forEach(tab => {
                    tab.classList.remove('active');
                });
                
                // Show selected tab
                document.getElementById(tabName).classList.add('active');
                event.target.classList.add('active');
                
                if (tabName === 'history') {
                    updateHistory();
                    updateStats();
                }
            }
            
            async function upload() {
                const fileInput = document.getElementById('fileInput');
                const file = fileInput.files[0];
                if (!file) {
                    showResult('<div class="error">⚠️ Please select an image first</div>');
                    return;
                }
                
                document.getElementById('analyzeBtn').disabled = true;
                document.getElementById('clearBtn').disabled = true;
                
                showResult('<div class="loading"><div class="spinner"></div><h3>🔬 Analyzing image...</h3><p>This may take a few seconds</p></div>');
                
                const formData = new FormData();
                formData.append('image', file);
                formData.append('threshold', currentThreshold);
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    
                    if (!response.ok) {
                        throw new Error(`Server error: ${response.status}`);
                    }
                    
                    const data = await response.json();
                    currentAnalysis = data;
                    displayResults(data);
                    addToHistory(data, file.name);
                    document.getElementById('downloadBtn').style.display = 'inline-block';
                    
                } catch (error) {
                    showResult(`<div class="error">❌ Error: ${error.message}</div>`);
                } finally {
                    document.getElementById('analyzeBtn').disabled = false;
                    document.getElementById('clearBtn').disabled = false;
                }
            }
            
            function displayResults(data) {
                const isNormal = data.is_normal;
                const confidence = (data.top_probability * 100).toFixed(1);
                
                let html = '<div class="result">';
                
                // Main prediction
                if (isNormal) {
                    html += '<div class="normal">✅ No Disease Detected</div>';
                } else {
                    html += `<div class="disease">⚠️ Disease Detected: ${data.top_class}</div>`;
                }
                
                html += `<div class="confidence">🎯 Confidence: ${confidence}%</div>`;
                
                // Disease information
                if (!isNormal && data.disease_info) {
                    html += `<div class="info-box">
                        <h4>📋 Medical Information</h4>
                        <p>${data.disease_info}</p>
                    </div>`;
                }
                
                html += '</div>';
                
                // Images
                html += '<div class="image-grid">';
                html += '<div class="image-card"><h4>📷 Original Image</h4><img src="/image/original" alt="Original"></div>';
                html += '<div class="image-card"><h4>🎨 Disease Region Highlight</h4><img src="/image/overlay" alt="Overlay"></div>';
                html += '<div class="image-card"><h4>🔥 Heatmap</h4><img src="/image/heatmap" alt="Heatmap"></div>';
                html += '</div>';
                
                // Detailed predictions
                html += '<div class="predictions">';
                html += '<h3>📊 Detailed Predictions</h3>';
                html += '<div class="table-container">';
                html += '<table><tr><th>Class</th><th>Probability</th><th>Detected</th><th>Type</th></tr>';
                
                data.predictions.forEach(pred => {
                    const yesNoClass = pred.yes ? 'yes' : 'no';
                    const yesNoText = pred.yes ? '✅ YES' : '❌ NO';
                    html += `<tr>
                        <td><strong>${pred.class}</strong></td>
                        <td>${(pred.probability * 100).toFixed(1)}%</td>
                        <td class="${yesNoClass}">${yesNoText}</td>
                        <td>${pred.group}</td>
                    </tr>`;
                });
                
                html += '</table></div></div>';
                
                showResult(html);
            }
            
            function showResult(html) {
                document.getElementById('result').innerHTML = html;
            }
            
            function clearResults() {
                document.getElementById('result').innerHTML = '';
                document.getElementById('fileInput').value = '';
                document.getElementById('downloadBtn').style.display = 'none';
                currentAnalysis = null;
            }
            
            function addToHistory(data, filename) {
                const historyItem = {
                    timestamp: new Date().toISOString(),
                    filename: filename,
                    top_class: data.top_class,
                    confidence: data.top_probability,
                    is_normal: data.is_normal
                };
                
                analysisHistory.unshift(historyItem);
                if (analysisHistory.length > 50) {
                    analysisHistory = analysisHistory.slice(0, 50);
                }
                
                localStorage.setItem('gastrovision_history', JSON.stringify(analysisHistory));
                updateHistory();
                updateStats();
            }
            
            function updateHistory() {
                const historyList = document.getElementById('historyList');
                if (analysisHistory.length === 0) {
                    historyList.innerHTML = '<p>No analysis history yet.</p>';
                    return;
                }
                
                let html = '';
                analysisHistory.forEach(item => {
                    const date = new Date(item.timestamp);
                    const dateStr = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
                    const statusClass = item.is_normal ? 'normal' : 'disease';
                    const statusText = item.is_normal ? 'Normal' : 'Disease';
                    
                    html += `<div class="history-item">
                        <div class="history-header">
                            <strong>${item.filename}</strong>
                            <span class="${statusClass}">${statusText}</span>
                        </div>
                        <div>${item.top_class} - ${(item.confidence * 100).toFixed(1)}%</div>
                        <div><small>${dateStr}</small></div>
                    </div>`;
                });
                
                historyList.innerHTML = html;
            }
            
            function updateStats() {
                const total = analysisHistory.length;
                const disease = analysisHistory.filter(item => !item.is_normal).length;
                const normal = analysisHistory.filter(item => item.is_normal).length;
                
                document.getElementById('totalAnalyses').textContent = total;
                document.getElementById('diseaseCount').textContent = disease;
                document.getElementById('normalCount').textContent = normal;
            }
            
            function clearHistory() {
                if (confirm('Are you sure you want to clear all history?')) {
                    analysisHistory = [];
                    localStorage.removeItem('gastrovision_history');
                    updateHistory();
                    updateStats();
                }
            }
            
            function downloadReport() {
                if (!currentAnalysis) return;
                
                const report = {
                    timestamp: new Date().toISOString(),
                    results: currentAnalysis,
                    threshold: currentThreshold
                };
                
                const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `gastrovision_report_${new Date().getTime()}.json`;
                a.click();
                URL.revokeObjectURL(url);
            }
            
            // Allow file selection on click anywhere in upload area
            document.querySelector('.upload').addEventListener('click', function(e) {
                if (e.target.tagName !== 'INPUT' && e.target.tagName !== 'BUTTON') {
                    document.getElementById('fileInput').click();
                }
            });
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

    # Get threshold from form
    threshold = float(request.form.get("threshold", 0.5))

    # Validate file type
    if not file.content_type.startswith('image/'):
        return jsonify({"error": "File must be an image"}), 400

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
        overlay, heatmap = overlay_cam(image, cam, top_class, top_prob)

        # Save images temporarily
        temp_dir = tempfile.gettempdir()
        original_path = os.path.join(temp_dir, "original.jpg")
        overlay_path = os.path.join(temp_dir, "overlay.jpg")
        heatmap_path = os.path.join(temp_dir, "heatmap.jpg")

        image.save(original_path)
        overlay.save(overlay_path)
        heatmap.save(heatmap_path)

        predictions = format_predictions(classes, probs, threshold, normal_classes, other_classes)

        result = {
            "top_class": top_class,
            "top_probability": top_prob,
            "is_normal": top_class in normal_classes,
            "predictions": predictions,
            "threshold": threshold,
            "disease_info": get_disease_info(top_class) if not top_class in normal_classes else None,
        }

        # Store paths for serving
        app.config["temp_images"] = {
            "original": original_path,
            "overlay": overlay_path,
            "heatmap": heatmap_path,
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Processing error: {str(e)}"}), 500

    finally:
        os.unlink(image_path)


@app.route("/image/<type>")
def get_image(type):
    if type not in app.config.get("temp_images", {}):
        return "Image not found", 404
    return send_file(app.config["temp_images"][type])


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large"}), 413


def main():
    parser = argparse.ArgumentParser(description="Gastrovision enhanced web interface")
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

    print(f"🚀 Starting Enhanced Gastrovision web interface on http://{args.host}:{args.port}")
    print(f"📊 Model loaded with {len(classes)} classes")
    print(f"🎯 Device: {device}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
