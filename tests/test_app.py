
import pytest
import sys
import os
import io

# Add project root to path so we can import app
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as client:
        yield client

def test_index_route(client):
    """Test the home page loads successfully"""
    response = client.get('/')
    assert response.status_code == 200
    assert b"Chronic Disease Prediction System" in response.data

def test_diabetes_page_load(client):
    """Test that diabetes prediction page loads"""
    response = client.get('/predict/diabetes')
    assert response.status_code == 200
    assert b"Diabetes Assessment" in response.data

def test_breast_cancer_page_load(client):
    """Test that breast cancer prediction page loads"""
    response = client.get('/predict/breast_cancer')
    assert response.status_code == 200
    assert b"Breast Cancer Diagnostic" in response.data

def test_thyroid_page_load(client):
    """Test that thyroid prediction page loads"""
    response = client.get('/predict/thyroid')
    assert response.status_code == 200
    assert b"Thyroid Disease Prediction" in response.data

def test_pcos_page_load(client):
    """Test that PCOS prediction page loads"""
    response = client.get('/predict/pcos')
    assert response.status_code == 200
    assert b"PCOS Prediction" in response.data

def test_diabetes_prediction(client):
    """Test diabetes prediction logic with dummy data"""
    data = {
        'Pregnancies': '2',
        'Glucose': '120',
        'BloodPressure': '70',
        'SkinThickness': '20',
        'Insulin': '79',
        'BMI': '25.0',
        'DiabetesPedigreeFunction': '0.5',
        'Age': '30'
    }
    response = client.post('/predict/diabetes', data=data)
    assert response.status_code == 200
    # Check if result is rendered. It could be "Diabetic" or "Non-Diabetic"
    assert (b"Diabetic" in response.data or b"Non-Diabetic" in response.data)

def test_breast_cancer_prediction(client):
    """Test breast cancer prediction logic with dummy data (30 features)"""
    # Generating 30 dummy feature inputs
    data = {f'feature_{i}': '1.0' for i in range(30)}
    
    response = client.post('/predict/breast_cancer', data=data)
    assert response.status_code == 200
    # Expected output contains 'Malignant' or 'Benign'
    assert (b"Malignant" in response.data or b"Benign" in response.data)

def test_thyroid_prediction(client):
    """Test thyroid prediction logic with dummy data"""
    # Features: T3_Resin, Serum_Thyroxin, Serum_Triiodothyronine, TSH, Max_TSH_Diff
    data = {
        'T3_Resin': '107',
        'Serum_Thyroxin': '10.1',
        'Serum_Triiodothyronine': '2.2',
        'TSH': '0.9',
        'Max_TSH_Diff': '1.6'
    }
    response = client.post('/predict/thyroid', data=data)
    assert response.status_code == 200
    assert (b"Normal" in response.data or b"Hypothyroid" in response.data or b"Hyperthyroid" in response.data)

def test_pcos_prediction(client):
    """Test PCOS prediction logic with dummy data"""
    # Using typical values
    data = {
        'Age': '25',
        'Weight': '60',
        'Height': '160',
        'BMI': '23.4',
        'CycleRI': '2',
        'CycleLength': '28',
        'FSH': '5.5',
        'LH': '4.2',
        'FSHLH': '1.3',
        'TSH': '2.1',
        'AMH': '3.5',
        'VitD3': '30',
        'PRG': '0.5',
        'FollicleL': '5',
        'FollicleR': '6'
    }
    response = client.post('/predict/pcos', data=data)
    assert response.status_code == 200
    assert (b"Infected" in response.data or b"Not Infected" in response.data)
