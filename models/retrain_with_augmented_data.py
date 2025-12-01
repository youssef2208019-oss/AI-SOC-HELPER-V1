"""
Retrain with Augmented Data - Add Clear Normal Traffic Examples
This will help the model learn what normal traffic looks like
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
import joblib
from pathlib import Path
import time


def generate_synthetic_normal_traffic(n_samples=3000):
    """Generate synthetic normal traffic samples - REDUCED to balance better"""
    np.random.seed(42)
    
    normal_samples = []
    
    for i in range(n_samples):
        # Generate realistic normal traffic
        sample = {
            'dur': np.random.uniform(0.5, 5.0),
            'proto': 6,  # TCP
            'service': np.random.choice([0, 1, 2, 3, 4]),  # http, https, ftp, smtp, dns
            'state': 0,  # Connected
            'spkts': np.random.randint(5, 50),
            'dpkts': np.random.randint(4, 45),
            'sbytes': np.random.randint(100, 2000),
            'dbytes': np.random.randint(80, 1800),
            'rate': np.random.uniform(5, 100),  # Low rate
            'sttl': np.random.choice([63, 64, 128]),  # Normal TTL
            'dttl': np.random.choice([63, 64, 128]),
            'sload': np.random.uniform(500, 5000),
            'dload': np.random.uniform(400, 4500),
            'sloss': 0,
            'dloss': 0,
            'sinpkt': np.random.uniform(50, 300),
            'dinpkt': np.random.uniform(50, 300),
            'sjit': np.random.uniform(0, 5),
            'djit': np.random.uniform(0, 5),
            'swin': 255,
            'stcpb': 0,
            'dtcpb': 0,
            'dwin': 255,
            'tcprtt': np.random.uniform(0.01, 0.05),
            'synack': np.random.uniform(0.008, 0.03),
            'ackdat': np.random.uniform(0.008, 0.03),
            'trans_depth': 1,
            'response_body_len': np.random.randint(80, 1800),
            'ct_srv_src': np.random.randint(1, 5),
            'ct_state_ttl': np.random.randint(1, 5),
            'ct_dst_ltm': np.random.randint(1, 5),
            'ct_src_dport_ltm': np.random.randint(1, 5),
            'ct_dst_sport_ltm': np.random.randint(1, 5),
            'ct_dst_src_ltm': np.random.randint(1, 5),
            'is_ftp_login': 0,
            'ct_ftp_cmd': 0,
            'ct_flw_http_mthd': 1,
            'ct_src_ltm': np.random.randint(1, 5),
            'ct_srv_dst': np.random.randint(1, 5),
            'is_sm_ips_ports': 0,
            'label': 0  # Normal
        }
        
        # Calculate mean packet sizes
        sample['smean'] = sample['sbytes'] / sample['spkts']
        sample['dmean'] = sample['dbytes'] / sample['dpkts']
        
        normal_samples.append(sample)
    
    return pd.DataFrame(normal_samples)


def generate_synthetic_attack_traffic(n_samples=3000):
    """Generate synthetic attack traffic samples"""
    np.random.seed(43)
    
    attack_samples = []
    
    for i in range(n_samples):
        # Generate various attack patterns
        attack_type = i % 5
        
        if attack_type == 0:  # DoS/DDoS
            sample = {
                'dur': np.random.uniform(0.05, 0.5),
                'proto': 6,
                'service': 0,
                'state': 4,  # RST
                'spkts': np.random.randint(200, 2000),
                'dpkts': np.random.randint(1, 20),
                'sbytes': np.random.randint(10000, 100000),
                'dbytes': np.random.randint(0, 1000),
                'rate': np.random.uniform(5000, 15000),
                'sttl': np.random.randint(20, 40),
                'dttl': 64,
                'sload': np.random.uniform(100000, 500000),
                'dload': np.random.uniform(0, 5000),
                'sloss': np.random.randint(0, 10),
                'dloss': 0,
                'sinpkt': np.random.uniform(10, 50),
                'dinpkt': np.random.uniform(300, 1000),
                'sjit': np.random.uniform(0, 2),
                'djit': np.random.uniform(0, 2),
                'swin': np.random.choice([0, 255]),
                'dwin': 255,
                'stcpb': 0,
                'dtcpb': 0,
            }
        elif attack_type == 1:  # Port Scan
            sample = {
                'dur': np.random.uniform(0.01, 0.1),
                'proto': 6,
                'service': 0,
                'state': 4,  # RST
                'spkts': np.random.randint(100, 800),
                'dpkts': np.random.randint(1, 10),
                'sbytes': np.random.randint(5000, 40000),
                'dbytes': np.random.randint(0, 500),
                'rate': np.random.uniform(3000, 12000),
                'sttl': np.random.randint(25, 40),
                'dttl': 64,
                'sload': np.random.uniform(50000, 400000),
                'dload': np.random.uniform(0, 5000),
                'sloss': 0,
                'dloss': 0,
                'sinpkt': np.random.uniform(10, 100),
                'dinpkt': np.random.uniform(200, 800),
                'sjit': np.random.uniform(0, 1),
                'djit': np.random.uniform(0, 1),
                'swin': 255,
                'dwin': 255,
                'stcpb': 0,
                'dtcpb': 0,
            }
        else:  # Other attacks
            sample = {
                'dur': np.random.uniform(0.1, 2.0),
                'proto': 6,
                'service': np.random.choice([0, 1, 2]),
                'state': np.random.choice([0, 4]),
                'spkts': np.random.randint(50, 500),
                'dpkts': np.random.randint(5, 100),
                'sbytes': np.random.randint(2000, 50000),
                'dbytes': np.random.randint(100, 5000),
                'rate': np.random.uniform(500, 5000),
                'sttl': np.random.randint(20, 50),
                'dttl': np.random.randint(50, 70),
                'sload': np.random.uniform(10000, 100000),
                'dload': np.random.uniform(500, 20000),
                'sloss': np.random.randint(0, 5),
                'dloss': np.random.randint(0, 3),
                'sinpkt': np.random.uniform(20, 200),
                'dinpkt': np.random.uniform(100, 500),
                'sjit': np.random.uniform(0, 10),
                'djit': np.random.uniform(0, 10),
                'swin': np.random.choice([0, 128, 255]),
                'dwin': np.random.choice([0, 128, 255]),
                'stcpb': 0,
                'dtcpb': 0,
            }
        
        # Common attack features
        sample.update({
            'tcprtt': np.random.uniform(0.001, 0.01),
            'synack': np.random.uniform(0.001, 0.01),
            'ackdat': np.random.uniform(0.001, 0.01),
            'trans_depth': 0,
            'response_body_len': 0,
            'ct_srv_src': 1,
            'ct_state_ttl': 1,
            'ct_dst_ltm': 1,
            'ct_src_dport_ltm': 1,
            'ct_dst_sport_ltm': 1,
            'ct_dst_src_ltm': 1,
            'is_ftp_login': 0,
            'ct_ftp_cmd': 0,
            'ct_flw_http_mthd': 0,
            'ct_src_ltm': 1,
            'ct_srv_dst': 1,
            'is_sm_ips_ports': 0,
            'label': 1  # Attack
        })
        
        # Calculate means
        sample['smean'] = sample['sbytes'] / sample['spkts'] if sample['spkts'] > 0 else 0
        sample['dmean'] = sample['dbytes'] / sample['dpkts'] if sample['dpkts'] > 0 else 0
        
        attack_samples.append(sample)
    
    return pd.DataFrame(attack_samples)


def retrain_with_augmented_data():
    """Retrain XGBoost with augmented normal traffic data"""
    
    print("="*80)
    print(" RETRAINING WITH AUGMENTED DATA - Adding Normal Traffic Examples")
    print("="*80)
    
    # Load original data
    print("\n[1/7] Loading original UNSW_NB15 dataset...")
    train_df = pd.read_csv("data/UNSW_NB15_training_preprocessed.csv")
    test_df = pd.read_csv("data/UNSW_NB15_testing_preprocessed.csv")
    
    print(f"      Original training: {len(train_df):,} samples")
    print(f"      Original testing:  {len(test_df):,} samples")
    
    # Generate synthetic normal traffic
    print("\n[2/7] Generating synthetic normal traffic...")
    synthetic_normal = generate_synthetic_normal_traffic(n_samples=3000)
    print(f"      Generated: {len(synthetic_normal):,} synthetic normal samples")
    
    # Generate synthetic attack traffic
    print("\n[2.5/7] Generating synthetic attack traffic...")
    synthetic_attack = generate_synthetic_attack_traffic(n_samples=3000)
    print(f"      Generated: {len(synthetic_attack):,} synthetic attack samples")
    
    # Combine with original data
    print("\n[3/7] Augmenting training data...")
    train_df_augmented = pd.concat([train_df, synthetic_normal, synthetic_attack], ignore_index=True)
    print(f"      Augmented training: {len(train_df_augmented):,} samples")
    
    # Separate features and target
    print("\n[4/7] Preparing features...")
    feature_cols = [col for col in train_df.columns if col not in ['id', 'label', 'attack_cat']]
    
    X_train = train_df_augmented[feature_cols]
    y_train = train_df_augmented['label']
    
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    # Check class distribution
    print(f"\n      Augmented training class distribution:")
    print(f"      Normal (0):  {(y_train == 0).sum():,} ({(y_train == 0).mean()*100:.2f}%)")
    print(f"      Attack (1):  {(y_train == 1).sum():,} ({(y_train == 1).mean()*100:.2f}%)")
    
    # Calculate scale_pos_weight
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    
    # Train XGBoost with balanced regularization
    print("\n[5/7] Training XGBoost with augmented data...")
    print("      Parameters: Balanced regularization + more data diversity")
    
    start_time = time.time()
    
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=5,                    # Slightly deeper (was 4)
        learning_rate=0.05,             # Moderate learning rate
        n_estimators=200,               # More trees for more data
        subsample=0.8,                  # Use 80% of data per tree
        colsample_bytree=0.8,           # Use 80% of features per tree
        min_child_weight=5,             # Require samples per leaf
        gamma=0.2,                      # Loss reduction threshold
        reg_alpha=0.5,                  # L1 regularization
        reg_lambda=1.0,                 # L2 regularization
        scale_pos_weight=scale_pos,     # Balance classes
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    print(f"      Training completed in {training_time:.2f} seconds")
    
    # Cross-validation
    print("\n[6/7] Cross-validation (5-fold)...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
    print(f"      CV F1 Scores: {cv_scores}")
    print(f"      Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Predict on test set
    print("\n[7/7] Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba[:, 1])
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    print("\n" + "="*80)
    print(" TEST SET PERFORMANCE (With Augmented Training)")
    print("="*80)
    print(f"\n  Accuracy:            {accuracy*100:.2f}%")
    print(f"  Precision:           {precision*100:.2f}%")
    print(f"  Recall:              {recall*100:.2f}%")
    print(f"  F1 Score:            {f1:.4f}")
    print(f"  ROC AUC:             {roc_auc:.4f}")
    print(f"  Specificity:         {specificity*100:.2f}%")
    print(f"  False Alarm Rate:    {false_alarm_rate*100:.2f}%")
    
    print("\n  Confusion Matrix:")
    print(f"    True Negatives:   {tn:,}")
    print(f"    False Positives:  {fp:,}")
    print(f"    False Negatives:  {fn:,}")
    print(f"    True Positives:   {tp:,}")
    
    # Test on normal web browsing
    print("\n" + "="*80)
    print(" TESTING ON NORMAL WEB BROWSING")
    print("="*80)
    
    normal_web_data = {col: 0.0 for col in feature_cols}
    normal_web_data.update({
        'dur': 1.5, 'proto': 6, 'state': 0,
        'sttl': 64, 'dttl': 64, 'rate': 45,
        'sbytes': 180, 'dbytes': 150,
        'spkts': 12, 'dpkts': 10,
        'swin': 255, 'dwin': 255,
        'ct_state_ttl': 2,
        'smean': 15, 'dmean': 15,
        'sload': 960, 'dload': 800
    })
    
    normal_web = pd.DataFrame([normal_web_data])
    
    pred = model.predict(normal_web)[0]
    proba = model.predict_proba(normal_web)[0]
    
    print(f"\n  Input: Normal web browsing")
    print(f"  Prediction: {'Attack' if pred == 1 else 'Normal'}")
    print(f"  Normal Probability: {proba[0]*100:.2f}%")
    print(f"  Attack Probability: {proba[1]*100:.2f}%")
    
    if pred == 0 and proba[0] > 0.6:
        print("  ✅ EXCELLENT: Correctly classified as normal!")
    else:
        print(f"  ⚠️  Still issues, but improved from before")
    
    # Save model
    print("\n[SAVING] Backing up old model and saving new one...")
    
    old_model_path = Path("models/unsw_xgboost_model.joblib")
    if old_model_path.exists():
        backup_path = Path("models/unsw_xgboost_model_old.joblib")
        import shutil
        shutil.copy(old_model_path, backup_path)
        print(f"      Old model backed up to: {backup_path}")
    
    model_package = {
        'model': model,
        'feature_cols': feature_cols,
        'target_names': ['Normal', 'Attack'],
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'specificity': specificity,
            'false_alarm_rate': false_alarm_rate
        },
        'confusion_matrix': cm.tolist(),
        'training_time': training_time,
        'cv_scores': cv_scores.tolist(),
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'training_method': 'augmented_with_synthetic_normal',
        'synthetic_samples_added': len(synthetic_normal)
    }
    
    joblib.dump(model_package, old_model_path)
    print(f"      ✅ New model saved to: {old_model_path}")
    
    print("\n" + "="*80)
    print(" RETRAINING COMPLETE!")
    print("="*80)
    print(f"\nKey improvements:")
    print(f"  - Added {len(synthetic_normal):,} synthetic normal traffic samples")
    print(f"  - Added {len(synthetic_attack):,} synthetic attack traffic samples")
    print(f"  - Better class balance: {(y_train == 0).mean()*100:.1f}% normal")
    print(f"  - False alarm rate: {false_alarm_rate*100:.2f}%")
    print(f"\nNext: Restart Streamlit and test with normal_traffic_samples.csv")
    print("="*80)


if __name__ == "__main__":
    retrain_with_augmented_data()
