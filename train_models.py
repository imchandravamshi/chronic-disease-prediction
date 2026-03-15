
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

# Ensure models directory exists
MODEL_DIR = 'models'
DATA_DIR = 'data'
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def save_model(model, name):
    with open(os.path.join(MODEL_DIR, f'{name}_model.pkl'), 'wb') as f:
        pickle.dump(model, f)

def save_scaler(scaler, name):
    with open(os.path.join(MODEL_DIR, f'{name}_scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

def evaluate_model(y_test, y_pred, name):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n--- {name} Performance ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    return acc

def train_breast_cancer():
    print("\nTraining Breast Cancer Model...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'breast-cancer.csv'))
    
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    
    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # SMOTE not strictly necessary for this balanced-ish dataset but user asked for imbalance handling
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    # Tuning hyperparameters to properly balance generalization without underfitting
    model = CatBoostClassifier(
        iterations=300, 
        depth=5, 
        learning_rate=0.08, 
        l2_leaf_reg=4, 
        verbose=0, 
        random_state=42
    )
    model.fit(X_train_scaled, y_train_res)
    
    evaluate_model(y_test, model.predict(X_test_scaled), "Breast Cancer")
    
    save_model(model, 'breast_cancer')
    save_scaler(scaler, 'breast_cancer') # Save scaler for consistency

def train_diabetes():
    print("\nTraining Diabetes Model...")
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'diabetes.csv'))
    except FileNotFoundError:
        print("Diabetes data not found. Run download_data.py first.")
        return

    # Basic Cleaning (0 to NaN handled in app/notebook usually but let's do simple fill here or rely on CatBoost)
    # CatBoost handles NaNs well, but let's standard scale.
    # Replace 0s in specific columns with mean
    cols_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_zero:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].mean())
        
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    # Slightly deeper tree for Diabetes database to separate complex overlapping classes
    model = CatBoostClassifier(iterations=400, depth=6, learning_rate=0.06, l2_leaf_reg=3, verbose=0, random_state=42)
    model.fit(X_train_scaled, y_train_res)
    
    evaluate_model(y_test, model.predict(X_test_scaled), "Diabetes")
    
    save_model(model, 'diabetes')
    save_scaler(scaler, 'diabetes')

def train_thyroid():
    print("\nTraining Thyroid Model...")
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'thyroid.csv'))
    except FileNotFoundError:
        print("Thyroid data not found.")
        return
        
    # Columns: ['T3_Resin', 'Serum_Thyroxin', 'Serum_Triiodothyronine', 'TSH', 'Max_TSH_Diff', 'Class']
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # SMOTE usually needed here for Thyoid classes
    try:
        sm = SMOTE(random_state=42, k_neighbors=1) # Low k because small dataset potentially
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    except ValueError:
        # Fallback if classes are too small
        X_train_res, y_train_res = X_train, y_train
        
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    model = CatBoostClassifier(iterations=300, depth=5, l2_leaf_reg=4, verbose=0, random_state=42, loss_function='MultiClass')
    model.fit(X_train_scaled, y_train_res)
    
    evaluate_model(y_test, model.predict(X_test_scaled), "Thyroid")
    
    save_model(model, 'thyroid')
    save_scaler(scaler, 'thyroid')

def train_pcos():
    print("\nTraining PCOS Model...")
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'pcos.csv'))
    except FileNotFoundError:
        print("PCOS data not found.")
        return

    # Selected Features for UI/Model (subset of 40 columns to keep it manageable but accurate)
    # Using exact names found in pcos_cols.txt
    selected_features = [
        'Age (yrs)', 'Weight (Kg)', 'Height(Cm)', 'BMI', 'Cycle(R/I)', 
        'Cycle length(days)', 'FSH(mIU/mL)', 'LH(mIU/mL)', 'FSH/LH', 
        'TSH (mIU/L)', 'AMH(ng/mL)', 'Vit D3 (ng/mL)', 'PRG(ng/mL)',
        'Follicle No. (L)', 'Follicle No. (R)'
    ]
    
    # Check if all columns exist
    missing_cols = [c for c in selected_features if c not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns in PCOS data: {missing_cols}")
        # Proceed with available ones only?
        selected_features = [c for c in selected_features if c in df.columns]
        
    X = df[selected_features]
    y = df['Target']
    
    # Handle non-numeric?
    # Cycle(R/I) is usually 2 or 4 (categorical-coded in some datasets)
    # Let's ensure all are numeric.
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        
    # Fill any NaNs
    X = X.fillna(X.mean())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    model = CatBoostClassifier(iterations=300, depth=5, l2_leaf_reg=4, verbose=0, random_state=42)
    model.fit(X_train_scaled, y_train_res)
    
    evaluate_model(y_test, model.predict(X_test_scaled), "PCOS")
    
    save_model(model, 'pcos')
    save_scaler(scaler, 'pcos')
    
    # Save the feature list so app knows what to expect
    with open(os.path.join(MODEL_DIR, 'pcos_features.pkl'), 'wb') as f:
        pickle.dump(selected_features, f)

if __name__ == '__main__':
    train_breast_cancer()
    train_diabetes()
    train_thyroid()
    train_pcos()
