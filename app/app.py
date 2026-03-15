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


# --- Insights Generator ---
def generate_diabetes_insights(feature_names, original_features):
    insights = []
    
    rules = {
        'Pregnancies': {'normal': 3, 'borderline': 5, 'msgs': ['Normal', 'Slightly increased risk', 'High number of pregnancies increases risk'], 'max_val': 15},
        'Glucose': {'normal': 99, 'borderline': 125, 'msgs': ['Normal fasting glucose', 'Borderline high (Prediabetes range)', 'High diabetes risk'], 'max_val': 250},
        'BloodPressure': {'normal': 80, 'borderline': 89, 'msgs': ['Normal BP', 'Elevated BP', 'High blood pressure'], 'max_val': 140},
        'SkinThickness': {'normal': 30, 'borderline': 40, 'msgs': ['Normal body fat layer', 'Slightly elevated', 'High body fat layer'], 'max_val': 80},
        'Insulin': {'normal': 166, 'borderline': 200, 'msgs': ['Normal insulin level', 'Elevated insulin', 'High insulin resistance risk'], 'max_val': 400},
        'BMI': {'normal': 24.9, 'borderline': 29.9, 'msgs': ['Healthy weight', 'Overweight', 'Obesity related diabetes risk'], 'max_val': 50},
        'DiabetesPedigreeFunction': {'normal': 0.5, 'borderline': 0.8, 'msgs': ['Low genetic risk', 'Moderate genetic risk', 'Strong genetic risk'], 'max_val': 2.5},
        'Age': {'normal': 40, 'borderline': 45, 'msgs': ['Lower risk age group', 'Moderate risk age group', 'Increased age-related risk'], 'max_val': 80}
    }
    
    for i, name in enumerate(feature_names):
        val = original_features[i]
        rule = rules.get(name)
        
        if rule:
            risk_pct = min(100, int((val / rule['max_val']) * 100))
            if risk_pct < 10: risk_pct = 15 # visually useful baseline
            
            if val <= rule['normal']:
                status = 'Normal'
                status_color = 'success'
                visual_type = 'circle'
                msg = rule['msgs'][0]
                severity = 0
            elif val <= rule['borderline']:
                status = 'Borderline'
                status_color = 'warning'
                visual_type = 'text_arrow'
                msg = rule['msgs'][1]
                severity = 1
            else:
                status = 'High Risk'
                status_color = 'danger'
                visual_type = 'bar'
                msg = rule['msgs'][2]
                severity = 2
                
            insights.append({
                'name': name,
                'value': f"{val:.1f}" if val % 1 != 0 else str(int(val)),
                'severity': severity,
                'risk_pct': risk_pct,
                'status': status,
                'status_color': status_color,
                'visual_type': visual_type,
                'msg': msg
            })
            
    # Sort by severity first, then by actual risk percentage
    insights.sort(key=lambda x: (x['severity'], x['risk_pct']), reverse=True)
    return insights[:6]

def generate_insights(feature_names, original_features, scaled_features):
    insights = []
    for i, name in enumerate(feature_names):
        orig_val = original_features[i]
        z_score = scaled_features[i]
        
        risk_pct = min(100, int((abs(z_score) / 3.0) * 100))
        
        if abs(z_score) <= 1.0:
            status = 'Normal'
            status_color = 'success'
            visual_type = 'circle'
            msg = 'Value is within the normal optimal range.'
        elif 1.0 < abs(z_score) <= 2.0:
            status = 'Elevated' if z_score > 0 else 'Low'
            status_color = 'warning'
            visual_type = 'text_arrow'
            msg = f'Value is {"higher" if z_score > 0 else "lower"} than average.'
        else:
            status = 'High' if z_score > 0 else 'Severe Low'
            status_color = 'danger'
            visual_type = 'bar'
            msg = f'Value is significantly {"higher" if z_score > 0 else "lower"} than average.'
            
        insights.append({
            'name': name,
            'value': f"{orig_val:.2f}",
            'z_score_abs': abs(z_score),
            'risk_pct': risk_pct,
            'status': status,
            'status_color': status_color,
            'visual_type': visual_type,
            'msg': msg
        })
        
    insights.sort(key=lambda x: x['z_score_abs'], reverse=True)
    return insights[:6]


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
            features_array_orig = np.array([features])
            features_array = features_array_orig.copy()
            
            if scalers['breast_cancer']:
                features_array = scalers['breast_cancer'].transform(features_array_orig)
                
            feature_names = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
                             'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
                             'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
                             'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se',
                             'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
                             'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst']
            insights = generate_insights(feature_names, features, features_array[0])
            
            model = models['breast_cancer']
            if model:
                prediction = model.predict(features_array)[0]
                result = "Malignant" if prediction == 1 else "Benign"
                return render_template('result.html', disease='Breast Cancer', result=result, insights=insights)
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
            features_array_orig = np.array([features])
            features_array = features_array_orig.copy()
            
            if scalers['diabetes']:
                features_array = scalers['diabetes'].transform(features_array_orig)
                
            feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
            insights = generate_diabetes_insights(feature_names, features)
            
            model = models['diabetes']
            if model:
                prediction = model.predict(features_array)[0]
                result = "Diabetic" if prediction == 1 else "Non-Diabetic"
                return render_template('result.html', disease='Diabetes', result=result, insights=insights)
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
            features_array_orig = np.array([features])
            features_array = features_array_orig.copy()
            
            if scalers['thyroid']:
                features_array = scalers['thyroid'].transform(features_array_orig)
                
            feature_names = ['T3_Resin', 'Serum_Thyroxin', 'Serum_Triiodothyronine', 'TSH', 'Max_TSH_Diff']
            insights = generate_insights(feature_names, features, features_array[0])
            
            model = models['thyroid']
            if model:
                prediction = model.predict(features_array)[0]
                pred_val = prediction[0] if isinstance(prediction, (list, np.ndarray)) else prediction
                classes = {0: 'Negative (Normal)', 1: 'Hypothyroid', 2: 'Hyperthyroid'}
                result = classes.get(int(pred_val), "Unknown")
                return render_template('result.html', disease='Thyroid', result=result, insights=insights)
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
            features_array_orig = np.array([features])
            features_array = features_array_orig.copy()
            
            if scalers['pcos']:
                features_array = scalers['pcos'].transform(features_array_orig)
                
            feature_names = ['Age', 'Weight', 'Height', 'BMI', 'CycleRI', 'CycleLength', 'FSH', 'LH', 'FSHLH', 'TSH', 'AMH', 'VitD3', 'PRG', 'FollicleL', 'FollicleR']
            insights = generate_insights(feature_names, features, features_array[0])
                
            model = models['pcos']
            if model:
                prediction = model.predict(features_array)[0]
                pred_val = prediction[0] if isinstance(prediction, (list, np.ndarray)) else prediction
                result = "Infected (PCOS Detected)" if int(pred_val) == 1 else "Not Infected (Normal)"
                return render_template('result.html', disease='PCOS', result=result, insights=insights)
        except Exception as e:
            flash(f"Error: {str(e)}")
            
    return render_template('predict_pcos.html')

if __name__ == '__main__':
    # Create DB if not exists
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)
