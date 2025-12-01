"""
Simplified Training - Focus on What Works
Bypasses problematic behavioral analytics parsing
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
from pathlib import Path


def extract_simple_features(df):
    """Extract features without complex behavioral analytics parsing"""
    
    features_df = df.copy()
    
    # Domain-specific features (CRITICAL for accuracy)
    print("   - Adding domain features...")
    features_df['has_alert'] = ((df['alert_type'].notna()) & (df['alert_type'] != 'None')).astype(int)
    features_df['has_signature'] = df['signature_id'].notna().astype(int)
    features_df['has_category'] = df['category'].notna().astype(int)
    features_df['risk_score'] = features_df['has_alert'] * 3 + features_df['has_signature'] * 2 + features_df['has_category']
    
    high_risk = ['ids_alert', 'auth', 'endpoint']
    features_df['is_high_risk_event'] = df['event_type'].isin(high_risk).astype(int)
    
    features_df['is_suspicious_action'] = df['action'].fillna('').str.lower().str.contains(
        'deny|block|quarantine|failed|suspicious|unauthorized', regex=True
    ).astype(int)
    
    # Temporal features
    print("   - Extracting temporal features...")
    features_df['timestamp'] = pd.to_datetime(df['timestamp'])
    features_df['hour'] = features_df['timestamp'].dt.hour
    features_df['day_of_week'] = features_df['timestamp'].dt.dayofweek
    features_df['is_weekend'] = (features_df['day_of_week'] >= 5).astype(int)
    features_df['is_business_hours'] = ((features_df['hour'] >= 8) & (features_df['hour'] <= 17)).astype(int)
    
    # Network features
    print("   - Extracting network features...")
    features_df['has_src_ip'] = df['src_ip'].notna().astype(int)
    features_df['has_dest_ip'] = df['dest_ip'].notna().astype(int)
    features_df['has_src_port'] = df['src_port'].notna().astype(int)
    features_df['has_dest_port'] = df['dest_port'].notna().astype(int)
    
    features_df['bytes_sent_filled'] = df['bytes_sent'].fillna(0)
    features_df['bytes_received_filled'] = df['bytes_received'].fillna(0)
    features_df['total_bytes'] = features_df['bytes_sent_filled'] + features_df['bytes_received_filled']
    features_df['log_bytes'] = np.log1p(features_df['total_bytes'])
    
    # Missing indicators
    print("   - Creating missing value indicators...")
    missing_cols = ['alert_type', 'signature_id', 'category', 'user', 'src_ip', 'dest_ip']
    for col in missing_cols:
        if col in df.columns:
            features_df[f'is_missing_{col}'] = df[col].isna().astype(int)
    
    # Categorical encoding
    print("   - Encoding categorical features...")
    categorical = ['event_type', 'action', 'protocol', 'device_type', 'cloud_service']
    encoders = {}
    
    for col in categorical:
        if col in df.columns:
            le = LabelEncoder()
            features_df[f'{col}_encoded'] = le.fit_transform(df[col].fillna('UNKNOWN').astype(str))
            encoders[col] = le
    
    return features_df, encoders


def train_simplified_model():
    """Train with simplified but effective features"""
    
    print("="*80)
    print(" SIMPLIFIED HIGH-ACCURACY TRAINING")
    print("="*80)
    
    # Load
    print("\n[1/5] Loading dataset...")
    df = pd.read_parquet("data/processed/advanced_siem_dataset_preprocessed.parquet")
    print(f"      {len(df):,} rows loaded")
    
    # Target
    severity_map = {'info': 0, 'low': 1, 'medium': 2, 'high': 3, 'critical': 4, 'emergency': 5}
    y = df['severity'].map(severity_map)
    
    # Split
    print("\n[2/5] Splitting data...")
    train_df, test_df, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(train_df):,} | Test: {len(test_df):,}")
    
    # Features
    print("\n[3/5] Extracting features...")
    train_features, encoders = extract_simple_features(train_df)
    
    # Select numeric columns only
    feature_cols = [
        'has_alert', 'has_signature', 'has_category', 'risk_score',
        'is_high_risk_event', 'is_suspicious_action',
        'hour', 'day_of_week', 'is_weekend', 'is_business_hours',
        'has_src_ip', 'has_dest_ip', 'has_src_port', 'has_dest_port',
        'bytes_sent_filled', 'bytes_received_filled', 'total_bytes', 'log_bytes',
        'is_missing_alert_type', 'is_missing_signature_id', 'is_missing_category',
        'is_missing_user', 'is_missing_src_ip', 'is_missing_dest_ip',
        'event_type_encoded', 'action_encoded', 'protocol_encoded',
        'device_type_encoded', 'cloud_service_encoded'
    ]
    
    X_train = train_features[feature_cols].fillna(0)
    print(f"      Feature matrix: {X_train.shape}")
    
    # Extract test features
    test_features, _ = extract_simple_features(test_df)
    X_test = test_features[feature_cols].fillna(0)
    
    # Train
    print("\n[4/5] Training XGBoost...")
    model = xgb.XGBClassifier(
        objective='multi:softmax',
        num_class=6,
        max_depth=12,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        gamma=0.05,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    
    model.fit(X_train, y_train, verbose=False)
    print("      Training complete!")
    
    # Evaluate
    print("\n[5/5] Evaluating...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n" + "="*80)
    print(" RESULTS")
    print("="*80)
    print(f"\nAccuracy: {accuracy*100:.2f}%")
    print(f"F1 Score: {f1:.4f}")
    print(f"\nBaseline: 20.64%")
    print(f"Improvement: +{(accuracy*100) - 20.64:.2f} percentage points")
    
    severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
    print(f"\nPer-Class Results:")
    print(classification_report(y_test, y_pred, target_names=severity_names, digits=3))
    
    # Top features
    print(f"\nTop 10 Most Important Features:")
    feat_imp = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    
    for idx, row in feat_imp.iterrows():
        print(f"   {row['feature']:30s} {row['importance']:.4f}")
    
    # Save
    print(f"\nSaving model...")
    model_pkg = {
        'model': model,
        'feature_cols': feature_cols,
        'encoders': encoders,
        'severity_map': severity_map,
        'severity_names': severity_names,
        'metrics': {
            'accuracy': float(accuracy),
            'f1_score': float(f1)
        }
    }
    
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model_pkg, "models/soc_final_model.joblib")
    print("Saved to: models/soc_final_model.joblib")
    
    print("\n" + "="*80)
    if accuracy > 0.60:
        print(f"EXCELLENT! {accuracy*100:.1f}% accuracy achieved!")
    elif accuracy > 0.40:
        print(f"GOOD IMPROVEMENT: {accuracy*100:.1f}% accuracy")
    else:
        print(f"MODERATE: {accuracy*100:.1f}% accuracy")
    print("="*80)


if __name__ == "__main__":
    train_simplified_model()
