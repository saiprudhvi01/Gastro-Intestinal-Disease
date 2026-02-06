from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from models import db, User, Patient, Doctor, Prediction, Message, DoctorPatientAssignment
from datetime import datetime
import os
import tempfile
import json
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
import argparse

app = Flask(__name__)
app.config['SECRET_KEY'] = 'gastrovision_secret_key_2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///gastrovision.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Initialize extensions
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Model variables
model = None
classes = []
normal_classes = []
other_classes = []
image_size = 224
device = None

DEFAULT_NORMAL_CLASSES = [
    "Cecum", "Duodenal bulb", "Gastroesophageal_junction_normal z-line",
    "Ileocecal valve", "Normal esophagus", "Normal mucosa and vascular pattern in the large bowel",
    "Normal stomach", "Pylorus", "Retroflex rectum", "Small bowel_terminal ileum"
]

DEFAULT_OTHER_CLASSES = ["Accessory tools"]

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            flash('Login successful!', 'success')
            
            if user.role == 'patient':
                return redirect(url_for('patient_dashboard'))
            elif user.role == 'doctor':
                return redirect(url_for('doctor_dashboard'))
            elif user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        try:
            username = request.form['username']
            email = request.form['email']
            password = request.form['password']
            role = request.form['role']
            
            print(f"Registration attempt: username={username}, email={email}, role={role}")
            
            if User.query.filter_by(username=username).first():
                flash('Username already exists', 'error')
                return redirect(url_for('register'))
            
            if User.query.filter_by(email=email).first():
                flash('Email already exists', 'error')
                return redirect(url_for('register'))
            
            user = User(username=username, email=email, role=role)
            user.set_password(password)
            
            db.session.add(user)
            db.session.commit()
            
            print(f"User created with ID: {user.id}")
            
            if role == 'patient':
                # Check if patient fields exist and are not empty
                dob = request.form.get('dob', '').strip()
                if not dob:
                    flash('Date of birth is required for patients', 'error')
                    return redirect(url_for('register'))
                    
                patient = Patient(
                    user_id=user.id,
                    first_name=request.form['first_name'],
                    last_name=request.form['last_name'],
                    date_of_birth=datetime.strptime(dob, '%Y-%m-%d').date(),
                    phone=request.form.get('phone', ''),
                    address=request.form.get('address', ''),
                    medical_history=request.form.get('medical_history', '')
                )
                db.session.add(patient)
                print(f"Patient created: {patient.first_name} {patient.last_name}")
                
            elif role == 'doctor':
                # Check if doctor fields exist and are not empty
                license_number = request.form.get('license_number', '').strip()
                if not license_number:
                    flash('License number is required for doctors', 'error')
                    return redirect(url_for('register'))
                    
                doctor = Doctor(
                    user_id=user.id,
                    first_name=request.form['first_name'],
                    last_name=request.form['last_name'],
                    specialization=request.form.get('specialization', ''),
                    license_number=license_number,
                    phone=request.form.get('phone', ''),
                    hospital=request.form.get('hospital', '')
                )
                db.session.add(doctor)
                print(f"Doctor created: Dr. {doctor.first_name} {doctor.last_name}")
            
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
            
        except Exception as e:
            print(f"Registration error: {str(e)}")
            flash(f'Registration error: {str(e)}', 'error')
            return redirect(url_for('register'))
    
    return render_template('register.html')

@app.route('/patient/dashboard')
@login_required
def patient_dashboard():
    if current_user.role != 'patient':
        flash('Access denied', 'error')
        return redirect(url_for('login'))
    
    patient = Patient.query.filter_by(user_id=current_user.id).first()
    predictions = Prediction.query.filter_by(patient_id=patient.id).order_by(Prediction.created_at.desc()).limit(10).all()
    messages = Message.query.filter_by(receiver_id=current_user.id, is_read=False).order_by(Message.created_at.desc()).limit(5).all()
    
    return render_template('patient_dashboard.html', patient=patient, predictions=predictions, messages=messages)

@app.route('/doctor/dashboard')
@login_required
def doctor_dashboard():
    if current_user.role != 'doctor':
        flash('Access denied', 'error')
        return redirect(url_for('login'))
    
    doctor = Doctor.query.filter_by(user_id=current_user.id).first()
    
    # For now, show all patients (in production, this would be assigned patients only)
    patients = Patient.query.all()
    
    # Get recent predictions for all patients
    recent_predictions = []
    for patient in patients:
        latest_pred = Prediction.query.filter_by(patient_id=patient.id).order_by(Prediction.created_at.desc()).first()
        if latest_pred:
            recent_predictions.append(latest_pred)
    
    recent_predictions.sort(key=lambda x: x.created_at, reverse=True)
    
    return render_template('doctor_dashboard.html', doctor=doctor, patients=patients, recent_predictions=recent_predictions[:10])

@app.route('/doctor/patient_details/<int:patient_id>')
@login_required
def patient_details(patient_id):
    if current_user.role != 'doctor':
        return jsonify({'error': 'Access denied'}), 403
    
    patient = Patient.query.get_or_404(patient_id)
    predictions = Prediction.query.filter_by(patient_id=patient.id).order_by(Prediction.created_at.desc()).all()
    
    # Calculate age
    today = datetime.now().date()
    age = today.year - patient.date_of_birth.year - ((today.month, today.day) < (patient.date_of_birth.month, patient.date_of_birth.day))
    
    return jsonify({
        'first_name': patient.first_name,
        'last_name': patient.last_name,
        'date_of_birth': patient.date_of_birth.strftime('%Y-%m-%d'),
        'age': age,
        'phone': patient.phone,
        'address': patient.address,
        'medical_history': patient.medical_history,
        'total_predictions': len(predictions),
        'last_prediction': predictions[0].top_class if predictions else None
    })

@app.route('/doctor/send_message', methods=['POST'])
@login_required
def send_message():
    if current_user.role != 'doctor':
        return jsonify({'success': False, 'error': 'Access denied'}), 403
    
    receiver_id = request.form.get('receiver_id')
    content = request.form.get('content')
    
    if not receiver_id or not content:
        return jsonify({'success': False, 'error': 'Missing required fields'})
    
    message = Message(
        sender_id=current_user.id,
        receiver_id=receiver_id,
        subject="Message from Dr. " + current_user.username,
        content=content
    )
    
    db.session.add(message)
    db.session.commit()
    
    return jsonify({'success': True})

@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    if current_user.role != 'admin':
        flash('Access denied', 'error')
        return redirect(url_for('login'))
    
    patients = Patient.query.all()
    doctors = Doctor.query.all()
    users = User.query.all()
    
    # Calculate performance metrics
    predictions = Prediction.query.all()
    total_predictions = len(predictions)
    
    if total_predictions > 0:
        avg_confidence = sum(p.top_probability for p in predictions) / total_predictions * 100
        normal_cases = sum(1 for p in predictions if p.is_normal)
        disease_cases = sum(1 for p in predictions if not p.is_normal)
    else:
        avg_confidence = 0
        normal_cases = 0
        disease_cases = 0
    
    return render_template('admin_dashboard.html', 
                         patients=patients, 
                         doctors=doctors, 
                         users=users,
                         total_predictions=total_predictions,
                         avg_confidence=avg_confidence,
                         normal_cases=normal_cases,
                         disease_cases=disease_cases)

@app.route('/admin/prediction_stats')
@login_required
def prediction_stats():
    if current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    # Load classes
    with open('outputs/classes.json', 'r') as f:
        classes_data = json.load(f)
    
    normal_classes = set(classes_data.get('normal_classes', []))
    all_classes = classes_data.get('classes', [])
    
    # Get all predictions
    predictions = Prediction.query.all()
    
    # Categorize predictions
    stats = {}
    total_by_category = {}
    
    for pred in predictions:
        category = 'Normal' if pred.is_normal else 'Disease'
        class_name = pred.top_class
        
        if class_name not in stats:
            stats[class_name] = {'count': 0, 'category': category}
        stats[class_name]['count'] += 1
        
        if category not in total_by_category:
            total_by_category[category] = 0
        total_by_category[category] += 1
    
    # Group by main categories
    normal_stats = {}
    disease_stats = {}
    
    for class_name, data in stats.items():
        if data['category'] == 'Normal':
            normal_stats[class_name] = data['count']
        else:
            disease_stats[class_name] = data['count']
    
    return jsonify({
        'total_predictions': len(predictions),
        'normal_total': total_by_category.get('Normal', 0),
        'disease_total': total_by_category.get('Disease', 0),
        'normal_classes': normal_stats,
        'disease_classes': disease_stats,
        'all_classes': stats
    })

@app.route('/admin/user_details/<int:user_id>')
@login_required
def admin_user_details(user_id):
    if current_user.role != 'admin':
        return jsonify({'error': 'Access denied'}), 403
    
    user = User.query.get_or_404(user_id)
    
    user_data = {
        'id': user.id,
        'username': user.username,
        'email': user.email,
        'role': user.role,
        'created_at': user.created_at.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Add role-specific details
    if user.role == 'patient':
        patient = Patient.query.filter_by(user_id=user.id).first()
        if patient:
            user_data.update({
                'first_name': patient.first_name,
                'last_name': patient.last_name,
                'date_of_birth': patient.date_of_birth.strftime('%Y-%m-%d'),
                'phone': patient.phone,
                'address': patient.address,
                'medical_history': patient.medical_history,
                'total_predictions': len(Prediction.query.filter_by(patient_id=patient.id).all())
            })
    elif user.role == 'doctor':
        doctor = Doctor.query.filter_by(user_id=user.id).first()
        if doctor:
            user_data.update({
                'first_name': doctor.first_name,
                'last_name': doctor.last_name,
                'specialization': doctor.specialization,
                'license_number': doctor.license_number,
                'phone': doctor.phone,
                'hospital': doctor.hospital
            })
    
    return jsonify(user_data)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if current_user.role != 'patient':
        return jsonify({"error": "Only patients can submit predictions"}), 403
    
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    threshold = float(request.form.get("threshold", 0.5))

    if not file.content_type.startswith('image/'):
        return jsonify({"error": "File must be an image"}), 400

    patient = Patient.query.filter_by(user_id=current_user.id).first()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        file.save(tmp.name)
        image_path = tmp.name

    try:
        # Process image and get prediction
        image, input_tensor = preprocess_image(image_path)
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_class = classes[top_idx]
        top_prob = float(probs[top_idx])

        # Generate GradCAM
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
        
        # Store paths for serving
        app.config["temp_images"] = {
            "original": original_path,
            "overlay": overlay_path,
            "heatmap": heatmap_path,
        }

        predictions = format_predictions(classes, probs, threshold, normal_classes, other_classes)
        
        # Save prediction to database
        prediction = Prediction(
            patient_id=patient.id,
            image_filename=file.filename,
            top_class=top_class,
            top_probability=top_prob,
            is_normal=top_class in normal_classes,
            threshold=threshold,
            predictions_json=json.dumps(predictions),
            disease_info=get_disease_info(top_class) if not top_class in normal_classes else None
        )
        
        db.session.add(prediction)
        db.session.commit()

        result = {
            "top_class": top_class,
            "top_probability": top_prob,
            "is_normal": top_class in normal_classes,
            "predictions": predictions,
            "threshold": threshold,
            "disease_info": get_disease_info(top_class) if not top_class in normal_classes else None,
            "prediction_id": prediction.id
        }

        return jsonify(result)

    except Exception as e:
        print(f"Error in predict: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Processing error: {str(e)}"}), 500

    finally:
        if os.path.exists(image_path):
            os.unlink(image_path)

@app.route("/image/<type>")
@login_required
def get_image(type):
    if not app.config.get("temp_images") or type not in app.config["temp_images"]:
        return "Image not found", 404
    return send_file(app.config["temp_images"][type])

@app.route('/messages')
@login_required
def messages():
    if current_user.role == 'patient':
        # Patients can only see messages from doctors
        sent_messages = Message.query.filter_by(sender_id=current_user.id).order_by(Message.created_at.desc()).all()
        received_messages = Message.query.filter_by(receiver_id=current_user.id).order_by(Message.created_at.desc()).all()
    elif current_user.role == 'doctor':
        # Doctors can see all their messages
        sent_messages = Message.query.filter_by(sender_id=current_user.id).order_by(Message.created_at.desc()).all()
        received_messages = Message.query.filter_by(receiver_id=current_user.id).order_by(Message.created_at.desc()).all()
    else:
        sent_messages = []
        received_messages = []
    
    return render_template('messages.html', sent_messages=sent_messages, received_messages=received_messages)

@app.route('/mark_message_read/<int:message_id>')
@login_required
def mark_message_read(message_id):
    message = Message.query.get_or_404(message_id)
    if message.receiver_id == current_user.id:
        message.mark_as_read()
    return redirect(url_for('messages'))

# Helper functions
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    return image, transform(image).unsqueeze(0)

def format_predictions(classes, probabilities, threshold, normal_classes, other_classes):
    results = []
    for class_name, prob in zip(classes, probabilities):
        results.append({
            "class": class_name,
            "probability": float(prob),
            "yes": bool(prob >= threshold),
            "group": "normal" if class_name in normal_classes else "other" if class_name in other_classes else "disease",
        })
    return results

def get_disease_info(class_name):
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

def init_model(model_path, classes_path, device_arg):
    global model, classes, normal_classes, other_classes, image_size, device
    
    # Load classes
    with open(classes_path, "r", encoding="utf-8") as file:
        class_info = json.load(file)
    classes = class_info["classes"]
    normal_classes = class_info.get("normal_classes") or DEFAULT_NORMAL_CLASSES
    other_classes = class_info.get("other_classes") or DEFAULT_OTHER_CLASSES
    
    # Load model
    model = mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(classes))
    
    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    image_size = checkpoint.get("image_size", 224)
    device = torch.device(device_arg)
    model.to(device)

def main():
    parser = argparse.ArgumentParser(description="Gastrovision multi-role web interface")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--classes-path", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normal-classes-file")
    parser.add_argument("--other-classes-file")
    args = parser.parse_args()

    with app.app_context():
        db.create_all()
        
    # Initialize the model
    init_model(args.model_path, args.classes_path, args.device)
    
    # Load additional class files if provided
    if args.normal_classes_file:
        with open(args.normal_classes_file, "r", encoding="utf-8") as file:
            global normal_classes
            normal_classes = [line.strip() for line in file if line.strip()]
    if args.other_classes_file:
        with open(args.other_classes_file, "r", encoding="utf-8") as file:
            global other_classes
            other_classes = [line.strip() for line in file if line.strip()]

    print(f"Starting multi-role server on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=True)

if __name__ == '__main__':
    main()
