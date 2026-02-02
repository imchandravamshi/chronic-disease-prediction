from flask import Flask, render_template, request, redirect, url_for, flash
import pickle
import numpy as np
import os
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
# Security & DB Configuration
app.secret_key = 'supersecretkey'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, 'users.db')
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{db_path}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize Extensions
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# --- Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- ML Setup ---
models = {}
MODEL_DIR = os.path.join(BASE_DIR, '..', 'models')

def load_model(name):
    path = os.path.join(MODEL_DIR, f'{name}_model.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    print(f"Model {name} not found at {path}")
    return None

def load_scaler(name):
    path = os.path.join(MODEL_DIR, f'{name}_scaler.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    print(f"Scaler {name} not found at {path}")
    return None

# Load resources once (or lazily)
models['breast_cancer'] = load_model('breast_cancer')
models['diabetes'] = load_model('diabetes')
models['thyroid'] = load_model('thyroid')
models['pcos'] = load_model('pcos')

scalers = {}
scalers['breast_cancer'] = load_scaler('breast_cancer')
scalers['diabetes'] = load_scaler('diabetes')
scalers['thyroid'] = load_scaler('thyroid')
scalers['pcos'] = load_scaler('pcos')


# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Username already exists')
            return redirect(url_for('signup'))
        
        new_user = User(username=username, password=generate_password_hash(password))
        db.session.add(new_user)
        db.session.commit()
        
        login_user(new_user)
        return redirect(url_for('index'))
        
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

# Protected Predictions Routes

@app.route('/predict/breast_cancer', methods=['GET', 'POST'])
@login_required # Login Required
def predict_breast_cancer():
    if request.method == 'POST':
        try:
            features = [float(x) for x in request.form.values()]
            features_array = np.array([features])
            
            if scalers['breast_cancer']:
                features_array = scalers['breast_cancer'].transform(features_array)
            
            model = models['breast_cancer']
            if model:
                prediction = model.predict(features_array)[0]
                result = "Malignant" if prediction == 1 else "Benign"
                return render_template('result.html', disease='Breast Cancer', result=result)
        except Exception as e:
            flash(f"Error: {str(e)}")
            
    return render_template('predict_breast_cancer.html')

@app.route('/predict/diabetes', methods=['GET', 'POST'])
@login_required # Login Required
def predict_diabetes():
    if request.method == 'POST':
        try:
            # Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age
            features = [
                float(request.form['Pregnancies']),
                float(request.form['Glucose']),
                float(request.form['BloodPressure']),
                float(request.form['SkinThickness']),
                float(request.form['Insulin']),
                float(request.form['BMI']),
                float(request.form['DiabetesPedigreeFunction']),
                float(request.form['Age'])
            ]
            features_array = np.array([features])
            
            if scalers['diabetes']:
                features_array = scalers['diabetes'].transform(features_array)
            
            model = models['diabetes']
            if model:
                prediction = model.predict(features_array)[0]
                result = "Diabetic" if prediction == 1 else "Non-Diabetic"
                return render_template('result.html', disease='Diabetes', result=result)
        except Exception as e:
            flash(f"Error: {str(e)}")
            
    return render_template('predict_diabetes.html')

@app.route('/predict/thyroid', methods=['GET', 'POST'])
@login_required # Login Required
def predict_thyroid():
    if request.method == 'POST':
        try:
            features = [
                float(request.form['T3_Resin']),
                float(request.form['Serum_Thyroxin']),
                float(request.form['Serum_Triiodothyronine']),
                float(request.form['TSH']),
                float(request.form['Max_TSH_Diff'])
            ]
            features_array = np.array([features])
            
            if scalers['thyroid']:
                features_array = scalers['thyroid'].transform(features_array)
            
            model = models['thyroid']
            if model:
                prediction = model.predict(features_array)[0]
                pred_val = prediction[0] if isinstance(prediction, (list, np.ndarray)) else prediction
                classes = {0: 'Negative (Normal)', 1: 'Hypothyroid', 2: 'Hyperthyroid'}
                result = classes.get(int(pred_val), "Unknown")
                return render_template('result.html', disease='Thyroid', result=result)
        except Exception as e:
            flash(f"Error: {str(e)}")
            
    return render_template('predict_thyroid.html')

@app.route('/predict/pcos', methods=['GET', 'POST'])
@login_required # Login Required
def predict_pcos():
    if request.method == 'POST':
        try:
            data = request.form
            features = [
                float(data['Age']),
                float(data['Weight']),
                float(data['Height']),
                float(data['BMI']),
                float(data['CycleRI']),
                float(data['CycleLength']),
                float(data['FSH']),
                float(data['LH']),
                float(data['FSHLH']),
                float(data['TSH']),
                float(data['AMH']),
                float(data['VitD3']),
                float(data['PRG']),
                float(data['FollicleL']),
                float(data['FollicleR'])
            ]
            features_array = np.array([features])
            
            if scalers['pcos']:
                features_array = scalers['pcos'].transform(features_array)
                
            model = models['pcos']
            if model:
                prediction = model.predict(features_array)[0]
                pred_val = prediction[0] if isinstance(prediction, (list, np.ndarray)) else prediction
                result = "Infected (PCOS Detected)" if int(pred_val) == 1 else "Not Infected (Normal)"
                return render_template('result.html', disease='PCOS', result=result)
        except Exception as e:
            flash(f"Error: {str(e)}")
            
    return render_template('predict_pcos.html')

if __name__ == '__main__':
    # Create DB if not exists
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)
