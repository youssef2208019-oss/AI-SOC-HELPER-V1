"""
Advanced Model Training with Improved Accuracy
Implements multiple strategies to boost model performance
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (classification_report, confusion_matrix, 
                             f1_score, precision_score, recall_score, accuracy_score)
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path
import sys
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent.parent))
from preprocessing.feature_extractor import LogFeatureExtractor


class ImprovedSOCModelTrainer:
    """Enhanced model trainer with multiple accuracy improvement techniques"""
    
    def __init__(self, model_path: str = "models/soc_improved_model.joblib"):
        self.model = None
        self.feature_extractor = LogFeatureExtractor()
        self.model_path = model_path
        self.severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
        self.training_metrics = {}
        self.scaler = StandardScaler()
        
    def load_and_analyze_data(self, data_path: str):
        """Load and perform correlation analysis"""
        print("="*80)
        print("LOADING AND ANALYZING DATA")
        print("="*80)
        
        df = pd.read_parquet(data_path)
        print(f"Dataset shape: {df.shape}")
        
        # Check correlation between features and severity
        print("\nAnalyzing feature-target correlation...")
        
        # Convert severity to numeric
        severity_map = {'info': 0, 'low': 1, 'medium': 2, 'high': 3, 'critical': 4, 'emergency': 5}
        df['severity_numeric'] = df['severity'].map(severity_map)
        
        # Check if alert_type and signature_id are strongly correlated with severity
        print("\nSeverity distribution by alert_type:")
        if 'alert_type' in df.columns:
            alert_severity = df.groupby('alert_type')['severity'].value_counts(normalize=True).unstack(fill_value=0)
            print(alert_severity.head(10))
        
        print("\nSeverity distribution by event_type:")
        event_severity = df.groupby('event_type')['severity'].value_counts(normalize=True).unstack(fill_value=0)
        print(event_severity)
        
        return df
    
    def enhanced_feature_engineering(self, df: pd.DataFrame):
        """Create additional features that might correlate better with severity"""
        print("\n" + "="*80)
        print("ENHANCED FEATURE ENGINEERING")
        print("="*80)
        
        df_enhanced = df.copy()
        
        # 1. Extract more from behavioral analytics
        def extract_advanced_behavioral(ba_string):
            features = {}
            try:
                if pd.notna(ba_string) and ba_string != 'None':
                    ba_dict = eval(ba_string) if isinstance(ba_string, str) else ba_string
                    features['ba_baseline_dev'] = ba_dict.get('baseline_deviation', 0) or 0
                    features['ba_entropy'] = ba_dict.get('entropy', 0) or 0
                    features['ba_freq_anomaly'] = 1 if ba_dict.get('frequency_anomaly') else 0
                    features['ba_seq_anomaly'] = 1 if ba_dict.get('sequence_anomaly') else 0
                else:
                    features['ba_baseline_dev'] = 0
                    features['ba_entropy'] = 0
                    features['ba_freq_anomaly'] = 0
                    features['ba_seq_anomaly'] = 0
            except:
                features['ba_baseline_dev'] = 0
                features['ba_entropy'] = 0
                features['ba_freq_anomaly'] = 0
                features['ba_seq_anomaly'] = 0
            return features
        
        behavioral_features = df_enhanced['behavioral_analytics'].apply(extract_advanced_behavioral).apply(pd.Series)
        df_enhanced = pd.concat([df_enhanced, behavioral_features], axis=1)
        
        # 2. High-value features based on domain knowledge
        df_enhanced['has_alert'] = ((df_enhanced['alert_type'].notna()) & 
                                    (df_enhanced['alert_type'] != 'None')).astype(int)
        df_enhanced['has_signature'] = df_enhanced['signature_id'].notna().astype(int)
        df_enhanced['has_category'] = df_enhanced['category'].notna().astype(int)
        
        # 3. Event type risk scoring (certain event types are inherently more severe)
        high_risk_events = ['ids_alert', 'auth', 'endpoint']
        df_enhanced['is_high_risk_event'] = df_enhanced['event_type'].isin(high_risk_events).astype(int)
        
        # 4. Action risk scoring
        suspicious_actions = ['deny', 'block', 'quarantine', 'failed', 'suspicious', 'unauthorized']
        df_enhanced['is_suspicious_action'] = df_enhanced['action'].fillna('').str.lower().apply(
            lambda x: 1 if any(word in str(x) for word in suspicious_actions) else 0
        )
        
        # 5. Network-based risk indicators
        df_enhanced['network_activity'] = ((df_enhanced['src_ip'].notna()) | 
                                           (df_enhanced['dst_ip'].notna())).astype(int)
        
        # 6. Combine multiple risk indicators
        df_enhanced['risk_score'] = (
            df_enhanced['has_alert'] * 3 +
            df_enhanced['has_signature'] * 2 +
            df_enhanced['is_high_risk_event'] * 2 +
            df_enhanced['is_suspicious_action'] * 2 +
            df_enhanced['ba_freq_anomaly'] * 1 +
            df_enhanced['ba_seq_anomaly'] * 1
        )
        
        print(f"Added {len(behavioral_features.columns) + 6} new features")
        print(f"Risk score range: {df_enhanced['risk_score'].min()} to {df_enhanced['risk_score'].max()}")
        
        return df_enhanced
    
    def prepare_data_with_improvements(self, df: pd.DataFrame, test_size: float = 0.2, use_smote: bool = True):
        """Prepare data with SMOTE for class imbalance"""
        print("\n" + "="*80)
        print("PREPARING DATA WITH IMPROVEMENTS")
        print("="*80)
        
        # Enhanced feature engineering
        df = self.enhanced_feature_engineering(df)
        
        # Extract features using the original extractor
        X, y = self.feature_extractor.fit_transform(df)
        
        # Add the new enhanced features
        enhanced_feature_cols = ['ba_baseline_dev', 'ba_entropy', 'ba_freq_anomaly', 
                                'ba_seq_anomaly', 'has_alert', 'has_signature', 
                                'has_category', 'is_high_risk_event', 'is_suspicious_action',
                                'network_activity', 'risk_score']
        
        for col in enhanced_feature_cols:
            if col in df.columns:
                X[col] = df[col].values
        
        print(f"\nEnhanced feature matrix shape: {X.shape}")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"Train set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        # Handle class imbalance with SMOTE
        if use_smote:
            print("\nApplying SMOTE to handle class imbalance...")
            print(f"Before SMOTE: {pd.Series(y_train).value_counts().sort_index().to_dict()}")
            
            smote = SMOTE(random_state=42, k_neighbors=5)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            
            print(f"After SMOTE: {pd.Series(y_train).value_counts().sort_index().to_dict()}")
            print(f"New train set: {X_train.shape}")
        
        # Feature scaling
        print("\nApplying feature scaling...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame to preserve column names
        X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
        X_test = pd.DataFrame(X_test_scaled, columns=X.columns)
        
        return X_train, X_test, y_train, y_test
    
    def train_optimized_model(self, X_train, y_train, X_test, y_test, tune_hyperparameters: bool = False):
        """Train with optimized hyperparameters"""
        print("\n" + "="*80)
        print("TRAINING OPTIMIZED XGBOOST MODEL")
        print("="*80)
        
        if tune_hyperparameters:
            print("Running hyperparameter tuning (this may take several minutes)...")
            
            param_grid = {
                'max_depth': [6, 8, 10],
                'learning_rate': [0.01, 0.05, 0.1],
                'n_estimators': [200, 300, 400],
                'min_child_weight': [1, 3, 5],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9]
            }
            
            xgb_model = xgb.XGBClassifier(
                objective='multi:softmax',
                num_class=6,
                random_state=42,
                n_jobs=-1,
                tree_method='hist'
            )
            
            grid_search = GridSearchCV(
                xgb_model, param_grid, cv=3, scoring='f1_weighted',
                verbose=2, n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_
            
            print(f"\nBest parameters: {grid_search.best_params_}")
            print(f"Best CV score: {grid_search.best_score_:.4f}")
            
        else:
            # Use pre-optimized parameters
            params = {
                'objective': 'multi:softmax',
                'num_class': 6,
                'max_depth': 10,
                'learning_rate': 0.05,
                'n_estimators': 400,
                'subsample': 0.9,
                'colsample_bytree': 0.9,
                'min_child_weight': 1,
                'gamma': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.5,
                'random_state': 42,
                'n_jobs': -1,
                'eval_metric': 'mlogloss',
                'tree_method': 'hist',
                'scale_pos_weight': 1  # Will help with imbalanced classes
            }
            
            print("Model parameters:")
            for key, value in params.items():
                print(f"  {key}: {value}")
            
            self.model = xgb.XGBClassifier(**params)
            
            print("\nTraining model...")
            eval_set = [(X_train, y_train), (X_test, y_test)]
            
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=50
            )
        
        print("\nTraining complete!")
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Comprehensive evaluation"""
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        y_pred = self.model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n✨ OVERALL METRICS:")
        print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        
        print(f"\n📊 CLASSIFICATION REPORT:")
        print(classification_report(
            y_test, y_pred, 
            target_names=self.severity_names,
            digits=4
        ))
        
        # Confusion matrix
        print(f"\n🔍 CONFUSION MATRIX:")
        cm = confusion_matrix(y_test, y_pred)
        print("Actual \\ Predicted ->")
        print(f"{'':12s} " + " ".join([f"{s:>12s}" for s in self.severity_names]))
        for i, severity in enumerate(self.severity_names):
            print(f"{severity:12s} " + " ".join([f"{cm[i,j]:12d}" for j in range(6)]))
        
        # Feature importance
        print(f"\n⭐ TOP 20 MOST IMPORTANT FEATURES:")
        feature_importance = pd.DataFrame({
            'feature': X_test.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for idx, row in feature_importance.head(20).iterrows():
            print(f"  {row['feature']:40s}: {row['importance']:.4f}")
        
        self.training_metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'timestamp': datetime.now().isoformat(),
            'test_samples': len(y_test)
        }
        
        return self.training_metrics
    
    def save_model(self):
        """Save improved model"""
        print(f"\n💾 Saving improved model to: {self.model_path}")
        
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'feature_extractor': self.feature_extractor,
            'scaler': self.scaler,
            'metrics': self.training_metrics,
            'severity_names': self.severity_names
        }
        
        joblib.dump(model_data, self.model_path)
        print("✓ Model saved successfully!")


def main():
    print("="*80)
    print(" 🚀 IMPROVED AI SOC HELPER - MODEL TRAINING")
    print("="*80)
    
    trainer = ImprovedSOCModelTrainer(model_path="models/soc_improved_model.joblib")
    
    # Load and analyze
    df = trainer.load_and_analyze_data("data/processed/advanced_siem_dataset_preprocessed.parquet")
    
    # Prepare data with improvements
    X_train, X_test, y_train, y_test = trainer.prepare_data_with_improvements(
        df, 
        test_size=0.2, 
        use_smote=True  # Use SMOTE to handle class imbalance
    )
    
    # Train optimized model
    trainer.train_optimized_model(
        X_train, y_train, X_test, y_test,
        tune_hyperparameters=False  # Set to True for full hyperparameter search (slower)
    )
    
    # Evaluate
    metrics = trainer.evaluate_model(X_test, y_test)
    
    # Save
    trainer.save_model()
    
    print("\n" + "="*80)
    print("✅ IMPROVED TRAINING COMPLETE")
    print("="*80)
    print(f"\n📊 Final Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"📊 Final F1 Score: {metrics['f1_score']:.4f}")
    print(f"\n💾 Model saved to: {trainer.model_path}")
    
    improvement = (metrics['accuracy'] - 0.2064) * 100
    if improvement > 0:
        print(f"\n🎉 Improvement over baseline: +{improvement:.2f} percentage points!")


if __name__ == "__main__":
    main()
