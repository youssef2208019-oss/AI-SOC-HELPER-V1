"""
Improved Model Training with Full Feature Engineering
Uses the existing LogFeatureExtractor + new domain features
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from preprocessing.feature_extractor import LogFeatureExtractor


def train_with_full_features():
    """Train with complete feature set"""
    
    print("="*80)
    print(" FULL FEATURE TRAINING - Maximum Accuracy Attempt")
    print("="*80)
    
    # Load data
    print("\n[1/6] Loading dataset...")
    df = pd.read_parquet("data/processed/advanced_siem_dataset_preprocessed.parquet")
    print(f"      Loaded: {len(df):,} rows x {len(df.columns)} columns")
    
    # Add critical domain features BEFORE feature extraction
    print("\n[2/6] Adding domain-specific features...")
    df['has_alert'] = ((df['alert_type'].notna()) & (df['alert_type'] != 'None')).astype(int)
    df['has_signature'] = df['signature_id'].notna().astype(int)
    df['has_category'] = df['category'].notna().astype(int)
    df['risk_score'] = df['has_alert'] * 3 + df['has_signature'] * 2 + df['has_category']
    
    high_risk_events = ['ids_alert', 'auth', 'endpoint']
    df['is_high_risk_event'] = df['event_type'].isin(high_risk_events).astype(int)
    
    df['is_suspicious_action'] = df['action'].fillna('').str.lower().str.contains(
        'deny|block|quarantine|failed|suspicious|unauthorized', regex=True
    ).astype(int)
    
    print(f"      Added 6 domain features")
    
    # Prepare target
    severity_map = {'info': 0, 'low': 1, 'medium': 2, 'high': 3, 'critical': 4, 'emergency': 5}
    y = df['severity'].map(severity_map)
    
    # Split first (to avoid data leakage)
    print("\n[3/6] Splitting into train/test sets...")
    train_df, test_df, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(train_df):,} | Test: {len(test_df):,}")
    
    # Extract features using existing pipeline
    print("\n[4/6] Extracting features with LogFeatureExtractor...")
    extractor = LogFeatureExtractor()
    X_train = extractor.fit_transform(train_df)
    X_test = extractor.transform(test_df)
    
    print(f"      Feature matrix: {X_train.shape[0]:,} rows x {X_train.shape[1]} features")
    
    # Train model
    print("\n[5/6] Training XGBoost with optimized parameters...")
    model = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=6,
        max_depth=10,
        learning_rate=0.1,
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    
    model.fit(X_train, y_train, verbose=False)
    print("      Training complete!")
    
    # Evaluate
    print("\n[6/6] Evaluating performance...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n" + "="*80)
    print(" FINAL RESULTS")
    print("="*80)
    print(f"\nAccuracy: {accuracy*100:.2f}%")
    print(f"F1 Score: {f1:.4f}")
    
    baseline = 20.64
    improvement = (accuracy * 100) - baseline
    print(f"\nBaseline:    {baseline:.2f}%")
    print(f"New Model:   {accuracy*100:.2f}%")
    print(f"Improvement: +{improvement:.2f} percentage points")
    
    severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
    print(f"\nPer-Class Performance:")
    print(classification_report(y_test, y_pred, target_names=severity_names, digits=3))
    
    # Save model with feature extractor
    print(f"\nSaving model and feature extractor...")
    model_package = {
        'model': model,
        'feature_extractor': extractor,
        'severity_map': severity_map,
        'severity_names': severity_names,
        'metrics': {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'baseline': baseline,
            'improvement': float(improvement)
        }
    }
    
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model_package, "models/soc_improved_model_v2.joblib")
    print("Saved to: models/soc_improved_model_v2.joblib")
    
    print("\n" + "="*80)
    if accuracy > 0.50:
        print(f"SUCCESS! Achieved {accuracy*100:.1f}% accuracy")
    elif accuracy > 0.30:
        print(f"MODERATE IMPROVEMENT: {accuracy*100:.1f}% accuracy")
    else:
        print(f"LIMITED IMPROVEMENT: {accuracy*100:.1f}% accuracy")
    print("="*80)
    
    return model_package


if __name__ == "__main__":
    train_with_full_features()
