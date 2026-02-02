
import pandas as pd
import numpy as np
import os
import requests
from sklearn.datasets import load_breast_cancer

DATA_DIR = 'data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# 1. Breast Cancer (Sklearn)
print("\n[Breast Cancer] Loading from Sklearn...")
data_bc = load_breast_cancer()
df_bc = pd.DataFrame(data_bc.data, columns=data_bc.feature_names)
df_bc['target'] = data_bc.target
df_bc.to_csv(os.path.join(DATA_DIR, 'breast_cancer.csv'), index=False)
print("Saved breast_cancer.csv. Shape:", df_bc.shape)

# 2. Diabetes (PIMA)
print("\n[Diabetes] Downloading PIMA dataset...")
url_diabetes = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns_diabetes = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
try:
    df_diabetes = pd.read_csv(url_diabetes, names=columns_diabetes)
    df_diabetes.to_csv(os.path.join(DATA_DIR, 'diabetes.csv'), index=False)
    print("Saved diabetes.csv. Shape:", df_diabetes.shape)
except Exception as e:
    print(f"Failed to download Diabetes data: {e}")

# 3. Thyroid (Real Dataset - New Thyroid)
print("\n[Thyroid] Downloading New Thyroid dataset...")
# Dataset info: Class 1=Normal, 2=Hyper, 3=Hypo
# Features: T3 resin uptake, Total Serum Thyroxin, Total Serum Triiodothyronine, Basal Thyroid-Stimulating Hormone, Max TSH diff
url_thyroid = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/new-thyroid.csv"
columns_thyroid = ['T3_Resin', 'Serum_Thyroxin', 'Serum_Triiodothyronine', 'TSH', 'Max_TSH_Diff', 'Class']
try:
    df_thyroid = pd.read_csv(url_thyroid, names=columns_thyroid)
    # Re-map class to 0, 1, 2 for consistency
    # Original: 1=Normal, 2=Hyper, 3=Hypo
    # Mapping: 1->0 (Normal), 3->1 (Hypo), 2->2 (Hyper)
    class_map = {1: 0, 3: 1, 2: 2}
    df_thyroid['Class'] = df_thyroid['Class'].map(class_map)
    
    df_thyroid.to_csv(os.path.join(DATA_DIR, 'thyroid.csv'), index=False)
    print("Saved thyroid.csv. Shape:", df_thyroid.shape)
    print("Thyroid Columns:", df_thyroid.columns.tolist())
    print(df_thyroid.head())
except Exception as e:
    print(f"Failed to download Thyroid data: {e}")
    
# 4. PCOS (Real Dataset from GitHub URL)
print("\n[PCOS] Downloading PCOS dataset...")
# Using a raw URL found in search results. This one is widely used (PCOS_data.csv).
url_pcos = "https://raw.githubusercontent.com/NEHAKIRANNAYAK/PCOS-Detection/main/PCOS_data.csv"
try:
    df_pcos = pd.read_csv(url_pcos)
    # Clean column names (strip whitespace)
    df_pcos.columns = [c.strip() for c in df_pcos.columns]
    
    # Drop likely useless columns if they exist
    cols_to_drop = [c for c in df_pcos.columns if 'Sl. No' in c or 'Patient File No' in c or 'Unnamed' in c]
    if cols_to_drop:
        df_pcos.drop(columns=cols_to_drop, inplace=True)
    
    # Handle "PCOS (Y/N)" target column - rename to Target
    if 'PCOS (Y/N)' in df_pcos.columns:
        df_pcos.rename(columns={'PCOS (Y/N)': 'Target'}, inplace=True)
        
    df_pcos.to_csv(os.path.join(DATA_DIR, 'pcos.csv'), index=False)
    print("Saved pcos.csv. Shape:", df_pcos.shape)
    print("PCOS Columns sample:", df_pcos.columns.tolist()) 
except Exception as e:
    print(f"Failed to download PCOS data: {e}")
