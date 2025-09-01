import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, brier_score_loss
import joblib
import json
import os
from typing import Tuple, Dict, Any
from datetime import datetime

MODELS_DIR = "./models"
LATEST_MODEL_PATH = os.path.join(MODELS_DIR, "latest.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

def ensure_models_directory():
    """Ensure the models directory exists."""
    os.makedirs(MODELS_DIR, exist_ok=True)

def fit_model(X: pd.DataFrame, y: pd.Series) -> Tuple[LogisticRegression, StandardScaler]:
    """
    Fit a logistic regression model with standardized features.
    Returns the fitted model and scaler.
    """
    # Standardize numeric features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit logistic regression
    model = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    model.fit(X_scaled, y)
    
    return model, scaler

def cross_validate(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> Dict[str, float]:
    """
    Perform time-based cross-validation.
    Returns dictionary with AUC and Brier scores.
    """
    # Sort by date to ensure chronological order
    if 'date' in X.columns:
        date_col = X['date']
        X_sorted = X.sort_values('date').drop('date', axis=1)
        y_sorted = y[X.sort_values('date').index]
    else:
        X_sorted = X
        y_sorted = y
    
    # Time series split
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    auc_scores = []
    brier_scores = []
    
    for train_idx, val_idx in tscv.split(X_sorted):
        X_train, X_val = X_sorted.iloc[train_idx], X_sorted.iloc[val_idx]
        y_train, y_val = y_sorted.iloc[train_idx], y_sorted.iloc[val_idx]
        
        # Fit model on training data
        model, scaler = fit_model(X_train, y_train)
        
        # Predict on validation data
        X_val_scaled = scaler.transform(X_val)
        y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
        
        # Calculate metrics
        auc = roc_auc_score(y_val, y_pred_proba)
        brier = brier_score_loss(y_val, y_pred_proba)
        
        auc_scores.append(auc)
        brier_scores.append(brier)
    
    return {
        'auc_mean': np.mean(auc_scores),
        'auc_std': np.std(auc_scores),
        'brier_mean': np.mean(brier_scores),
        'brier_std': np.std(brier_scores)
    }

def save_model(model: LogisticRegression, scaler: StandardScaler, feature_names: list, 
               cv_scores: Dict[str, float], X_sample: pd.DataFrame = None):
    """
    Save the trained model and metadata.
    """
    ensure_models_directory()
    
    # Save model and scaler
    model_data = {
        'model': model,
        'scaler': scaler
    }
    joblib.dump(model_data, LATEST_MODEL_PATH)
    
    # Save metadata
    metadata = {
        'feature_names': feature_names,
        'timestamp': datetime.now().isoformat(),
        'cv_scores': cv_scores,
        'model_type': 'LogisticRegression',
        'model_params': {'C': 1.0}
    }
    
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)

def load_model() -> Tuple[LogisticRegression, StandardScaler, Dict[str, Any]]:
    """
    Load the latest trained model and metadata.
    """
    if not os.path.exists(LATEST_MODEL_PATH):
        raise FileNotFoundError("No trained model found. Please train a model first.")
    
    # Load model and scaler
    model_data = joblib.load(LATEST_MODEL_PATH)
    model = model_data['model']
    scaler = model_data['scaler']
    
    # Load metadata
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    
    return model, scaler, metadata

def predict_proba(X: pd.DataFrame) -> np.ndarray:
    """
    Make probability predictions using the latest trained model.
    """
    model, scaler, metadata = load_model()
    
    # Ensure X has the same features as training data
    expected_features = metadata['feature_names']
    if list(X.columns) != expected_features:
        raise ValueError(f"Expected features: {expected_features}, got: {list(X.columns)}")
    
    # Scale features and predict
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]

def get_feature_importance() -> Dict[str, float]:
    """
    Get feature importance from the trained model.
    """
    model, _, metadata = load_model()
    
    # Get feature importance (coefficients for logistic regression)
    importance = dict(zip(metadata['feature_names'], model.coef_[0]))
    return importance

def model_exists() -> bool:
    """
    Check if a trained model exists.
    """
    return os.path.exists(LATEST_MODEL_PATH) and os.path.exists(METADATA_PATH)
