from app_multi_role import app, db, User, Patient, Doctor, Prediction
from datetime import datetime, timedelta
import json

def create_demo_users():
    with app.app_context():
        # Clear existing demo users
        User.query.filter(User.username.in_(['patient', 'doctor', 'admin'])).delete(synchronize_session='fetch')
        db.session.commit()
        
        # Create demo patient
        patient_user = User(
            username='patient',
            email='patient@gastrovision.com',
            role='patient'
        )
        patient_user.set_password('123')
        db.session.add(patient_user)
        db.session.commit()
        
        patient = Patient(
            user_id=patient_user.id,
            first_name='John',
            last_name='Doe',
            date_of_birth=datetime(1990, 5, 15).date(),
            phone='555-0101',
            address='123 Main St, City, State',
            medical_history='No significant medical history. Regular checkups.'
        )
        db.session.add(patient)
        db.session.commit()
        
        # Create demo predictions for patient
        sample_predictions = [
            {
                'image_filename': 'sample_colonoscopy_1.jpg',
                'top_class': 'Normal mucosa and vascular pattern in the large bowel',
                'top_probability': 0.85,
                'is_normal': True,
                'threshold': 0.5,
                'predictions_json': json.dumps([
                    {'class': 'Normal mucosa and vascular pattern in the large bowel', 'probability': 0.85, 'yes': True, 'group': 'normal'},
                    {'class': 'Colon polyps', 'probability': 0.10, 'yes': False, 'group': 'disease'},
                    {'class': 'Ulcer', 'probability': 0.05, 'yes': False, 'group': 'disease'}
                ]),
                'disease_info': None,
                'created_at': datetime.now() - timedelta(days=2)
            },
            {
                'image_filename': 'sample_endoscopy_2.jpg',
                'top_class': 'Colon polyps',
                'top_probability': 0.72,
                'is_normal': False,
                'threshold': 0.5,
                'predictions_json': json.dumps([
                    {'class': 'Colon polyps', 'probability': 0.72, 'yes': True, 'group': 'disease'},
                    {'class': 'Normal mucosa and vascular pattern in the large bowel', 'probability': 0.20, 'yes': False, 'group': 'normal'},
                    {'class': 'Ulcer', 'probability': 0.08, 'yes': False, 'group': 'disease'}
                ]),
                'disease_info': 'Small growths on the lining of the colon. Most are benign but some can become cancerous.',
                'created_at': datetime.now() - timedelta(days=1)
            }
        ]
        
        for pred_data in sample_predictions:
            prediction = Prediction(
                patient_id=patient.id,
                **pred_data
            )
            db.session.add(prediction)
        
        # Create demo doctor
        doctor_user = User(
            username='doctor',
            email='doctor@gastrovision.com',
            role='doctor'
        )
        doctor_user.set_password('123')
        db.session.add(doctor_user)
        db.session.commit()
        
        doctor = Doctor(
            user_id=doctor_user.id,
            first_name='Sarah',
            last_name='Smith',
            specialization='Gastroenterology',
            license_number='MD123456',
            phone='555-0102',
            hospital='General Hospital'
        )
        db.session.add(doctor)
        
        # Create demo admin
        admin_user = User(
            username='admin',
            email='admin@gastrovision.com',
            role='admin'
        )
        admin_user.set_password('123')
        db.session.add(admin_user)
        
        db.session.commit()
        print("Demo users created successfully!")
        print("Patient: username='patient', password='123'")
        print("Doctor: username='doctor', password='123'")
        print("Admin: username='admin', password='123'")
        print("Sample predictions created for patient")

if __name__ == '__main__':
    create_demo_users()
