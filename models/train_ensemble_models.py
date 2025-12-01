"""
Multi-Model Ensemble Training for Better Accuracy
Tests Random Forest, Gradient Boosting, Extra Trees, and Voting Ensemble
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def prepare_features(df, encoders=None, fit=True):
    """Prepare features for training"""
    
    features_df = df.copy()
    
    # Critical domain features
    features_df['has_alert'] = ((df['alert_type'].notna()) & (df['alert_type'] != 'None')).astype(int)
    features_df['has_signature'] = df['signature_id'].notna().astype(int)
    features_df['has_category'] = df['category'].notna().astype(int)
    features_df['risk_score'] = features_df['has_alert'] * 3 + features_df['has_signature'] * 2 + features_df['has_category']
    
    high_risk = ['ids_alert', 'auth', 'endpoint']
    features_df['is_high_risk_event'] = df['event_type'].isin(high_risk).astype(int)
    
    features_df['is_suspicious_action'] = df['action'].fillna('').str.lower().str.contains(
        'deny|block|quarantine|failed|suspicious|unauthorized', regex=True
    ).astype(int)
    
    # Temporal
    features_df['timestamp'] = pd.to_datetime(df['timestamp'])
    features_df['hour'] = features_df['timestamp'].dt.hour
    features_df['day_of_week'] = features_df['timestamp'].dt.dayofweek
    features_df['is_weekend'] = (features_df['day_of_week'] >= 5).astype(int)
    features_df['is_business_hours'] = ((features_df['hour'] >= 8) & (features_df['hour'] <= 17)).astype(int)
    
    # Network
    features_df['has_src_ip'] = df['src_ip'].notna().astype(int)
    features_df['has_dst_ip'] = df['dst_ip'].notna().astype(int)
    features_df['has_src_port'] = df['src_port'].notna().astype(int)
    features_df['has_dst_port'] = df['dst_port'].notna().astype(int)
    features_df['bytes_filled'] = df['bytes'].fillna(0)
    features_df['log_bytes'] = np.log1p(features_df['bytes_filled'])
    features_df['duration_filled'] = df['duration'].fillna(0)
    
    # Missing indicators
    for col in ['alert_type', 'signature_id', 'user', 'src_ip']:
        if col in df.columns:
            features_df[f'missing_{col}'] = df[col].isna().astype(int)
    
    # Categorical encoding
    categorical = ['event_type', 'action', 'protocol', 'device_type', 'cloud_service']
    
    if fit:
        encoders = {}
        for col in categorical:
            if col in df.columns:
                le = LabelEncoder()
                features_df[f'{col}_enc'] = le.fit_transform(df[col].fillna('UNKNOWN').astype(str))
                encoders[col] = le
    else:
        for col in categorical:
            if col in df.columns and col in encoders:
                features_df[f'{col}_enc'] = encoders[col].transform(df[col].fillna('UNKNOWN').astype(str))
    
    feature_cols = [
        'has_alert', 'has_signature', 'has_category', 'risk_score',
        'is_high_risk_event', 'is_suspicious_action',
        'hour', 'day_of_week', 'is_weekend', 'is_business_hours',
        'has_src_ip', 'has_dst_ip', 'has_src_port', 'has_dst_port',
        'bytes_filled', 'log_bytes', 'duration_filled',
        'missing_alert_type', 'missing_signature_id', 'missing_user', 'missing_src_ip',
        'event_type_enc', 'action_enc', 'protocol_enc', 'device_type_enc', 'cloud_service_enc'
    ]
    
    X = features_df[feature_cols].fillna(0)
    
    return X, encoders, feature_cols


def train_all_models():
    """Train and compare multiple models"""
    
    print("="*80)
    print(" MULTI-MODEL ENSEMBLE TRAINING")
    print("="*80)
    
    # Load data
    print("\n[1/6] Loading dataset...")
    df = pd.read_parquet("data/processed/advanced_siem_dataset_preprocessed.parquet")
    print(f"      Loaded: {len(df):,} rows")
    
    # Target
    severity_map = {'info': 0, 'low': 1, 'medium': 2, 'high': 3, 'critical': 4, 'emergency': 5}
    severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
    y = df['severity'].map(severity_map)
    
    # Split
    print("\n[2/6] Splitting data...")
    train_df, test_df, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(train_df):,} | Test: {len(test_df):,}")
    
    # Features
    print("\n[3/6] Preparing features...")
    X_train, encoders, feature_cols = prepare_features(train_df, fit=True)
    X_test, _, _ = prepare_features(test_df, encoders=encoders, fit=False)
    print(f"      Features: {X_train.shape[1]}")
    
    results = {}
    
    # Model 1: Random Forest (robust to weak signals)
    print("\n[4/6] Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred, average='weighted')
    results['Random Forest'] = {'accuracy': rf_acc, 'f1': rf_f1, 'predictions': rf_pred}
    print(f"      Accuracy: {rf_acc*100:.2f}% | F1: {rf_f1:.4f}")
    
    # Model 2: Gradient Boosting (robust ensemble)
    print("\n[5/6] Training Gradient Boosting...")
    gb_model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        verbose=0
    )
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)
    gb_acc = accuracy_score(y_test, gb_pred)
    gb_f1 = f1_score(y_test, gb_pred, average='weighted')
    results['Gradient Boosting'] = {'accuracy': gb_acc, 'f1': gb_f1, 'predictions': gb_pred}
    print(f"      Accuracy: {gb_acc*100:.2f}% | F1: {gb_f1:.4f}")
    
    # Model 3: Voting Ensemble
    print("\n[6/6] Training Voting Ensemble...")
    voting_model = VotingClassifier(
        estimators=[
            ('rf', rf_model),
            ('gb', gb_model)
        ],
        voting='soft',
        n_jobs=-1
    )
    voting_model.fit(X_train, y_train)
    voting_pred = voting_model.predict(X_test)
    voting_acc = accuracy_score(y_test, voting_pred)
    voting_f1 = f1_score(y_test, voting_pred, average='weighted')
    results['Voting Ensemble'] = {'accuracy': voting_acc, 'f1': voting_f1, 'predictions': voting_pred}
    print(f"      Accuracy: {voting_acc*100:.2f}% | F1: {voting_f1:.4f}")
    
    # Compare results
    print("\n" + "="*80)
    print(" MODEL COMPARISON")
    print("="*80)
    print(f"\n{'Model':<20} {'Accuracy':<12} {'F1 Score':<12} {'vs Baseline'}")
    print("-"*80)
    
    baseline = 20.64
    best_model_name = None
    best_acc = 0
    
    for model_name, metrics in results.items():
        acc_pct = metrics['accuracy'] * 100
        improvement = acc_pct - baseline
        symbol = "***" if acc_pct == max([r['accuracy']*100 for r in results.values()]) else ""
        print(f"{model_name:<20} {acc_pct:>6.2f}%      {metrics['f1']:>6.4f}      +{improvement:>5.2f}pp {symbol}")
        
        if metrics['accuracy'] > best_acc:
            best_acc = metrics['accuracy']
            best_model_name = model_name
    
    print("\n" + "="*80)
    print(f" BEST MODEL: {best_model_name}")
    print("="*80)
    
    best_pred = results[best_model_name]['predictions']
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, best_pred, target_names=severity_names, digits=3))
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, best_pred)
    cm_df = pd.DataFrame(cm, index=severity_names, columns=severity_names)
    print(cm_df)
    
    # Save best model
    print(f"\nSaving best model ({best_model_name})...")
    
    if best_model_name == 'Random Forest':
        best_model = rf_model
    elif best_model_name == 'Gradient Boosting':
        best_model = gb_model
    else:
        best_model = voting_model
    
    model_pkg = {
        'model': best_model,
        'model_type': best_model_name,
        'encoders': encoders,
        'feature_cols': feature_cols,
        'severity_map': severity_map,
        'severity_names': severity_names,
        'metrics': {
            'accuracy': float(best_acc),
            'f1_score': float(results[best_model_name]['f1']),
            'baseline': baseline,
            'improvement': float((best_acc * 100) - baseline)
        },
        'all_results': {k: {'accuracy': float(v['accuracy']), 'f1': float(v['f1'])} 
                        for k, v in results.items()}
    }
    
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model_pkg, "models/soc_best_ensemble_model.joblib")
    print(f"Saved to: models/soc_best_ensemble_model.joblib")
    
    # Feature importance
    print(f"\nTop 15 Most Important Features:")
    if hasattr(best_model, 'feature_importances_'):
        feat_imp = pd.DataFrame({
            'feature': feature_cols,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False).head(15)
        
        for idx, row in feat_imp.iterrows():
            print(f"   {row['feature']:30s} {row['importance']:.4f}")
    
    print("\n" + "="*80)
    if best_acc > 0.60:
        print(f"EXCELLENT! Achieved {best_acc*100:.1f}% accuracy!")
    elif best_acc > 0.40:
        print(f"GOOD! Achieved {best_acc*100:.1f}% accuracy (improved from 20.64%)")
    elif best_acc > 0.25:
        print(f"MODERATE improvement: {best_acc*100:.1f}% accuracy")
    else:
        print(f"Limited improvement: {best_acc*100:.1f}% accuracy")
    print("="*80)
    
    return model_pkg


if __name__ == "__main__":
    train_all_models()
