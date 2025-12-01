"""
XGBoost Model Training for AI SOC Helper
Trains severity prediction model with focus on reducing false positives
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix, 
                             f1_score, precision_score, recall_score, accuracy_score)
import joblib
from pathlib import Path
import sys
import json
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from preprocessing.feature_extractor import LogFeatureExtractor


class SOCModelTrainer:
    """Train and evaluate XGBoost model for SIEM log severity prediction"""
    
    def __init__(self, model_path: str = "models/soc_xgboost_model.joblib"):
        self.model = None
        self.feature_extractor = LogFeatureExtractor()
        self.model_path = model_path
        self.severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
        self.training_metrics = {}
        
    def load_data(self, data_path: str, sample_size: int = None):
        """Load and optionally sample the dataset"""
        print(f"Loading data from: {data_path}")
        df = pd.read_parquet(data_path)
        
        if sample_size:
            print(f"Sampling {sample_size:,} records...")
            df = df.sample(n=min(sample_size, len(df)), random_state=42)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Severity distribution:\n{df['severity'].value_counts()}")
        
        return df
    
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2):
        """Prepare features and split into train/test sets"""
        print("\n" + "="*80)
        print("PREPARING DATA FOR TRAINING")
        print("="*80)
        
        # Extract features
        X, y = self.feature_extractor.fit_transform(df)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"\nTrain set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"\nTarget distribution in train set:\n{pd.Series(y_train).value_counts().sort_index()}")
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train, y_train, X_test, y_test):
        """Train XGBoost classifier"""
        print("\n" + "="*80)
        print("TRAINING XGBOOST MODEL")
        print("="*80)
        
        # XGBoost parameters optimized for security log classification
        params = {
            'objective': 'multi:softmax',
            'num_class': 6,
            'max_depth': 8,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1,
            'random_state': 42,
            'n_jobs': -1,
            'eval_metric': 'mlogloss',
            'tree_method': 'hist'  # Faster training
        }
        
        print("Model parameters:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        
        # Train model
        print("\nTraining model...")
        self.model = xgb.XGBClassifier(**params)
        
        # Train with eval set for early stopping monitoring
        eval_set = [(X_train, y_train), (X_test, y_test)]
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=50  # Print every 50 iterations
        )
        
        print("\nTraining complete!")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Comprehensive model evaluation"""
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Overall metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        
        # Per-class metrics
        print(f"\nClassification Report:")
        print(classification_report(
            y_test, y_pred, 
            target_names=self.severity_names,
            digits=4
        ))
        
        # Confusion matrix
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print("Predicted ->")
        print(f"{'':12s} " + " ".join([f"{s:>12s}" for s in self.severity_names]))
        for i, severity in enumerate(self.severity_names):
            print(f"{severity:12s} " + " ".join([f"{cm[i,j]:12d}" for j in range(6)]))
        
        # Feature importance
        print(f"\nTop 20 Most Important Features:")
        feature_importance = pd.DataFrame({
            'feature': X_test.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for idx, row in feature_importance.head(20).iterrows():
            print(f"  {row['feature']:35s}: {row['importance']:.4f}")
        
        # Store metrics
        self.training_metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'timestamp': datetime.now().isoformat(),
            'test_samples': len(y_test),
            'confusion_matrix': cm.tolist(),
            'feature_importance': feature_importance.head(20).to_dict('records')
        }
        
        return self.training_metrics
    
    def analyze_false_positives(self, X_test, y_test):
        """Analyze false positive patterns for critical severities"""
        print("\n" + "="*80)
        print("FALSE POSITIVE ANALYSIS")
        print("="*80)
        
        y_pred = self.model.predict(X_test)
        
        # Focus on high-severity false positives
        critical_classes = [3, 4, 5]  # high, critical, emergency
        
        for severity_class in critical_classes:
            severity_name = self.severity_names[severity_class]
            
            # False positives: predicted as this severity but actually lower
            fp_mask = (y_pred == severity_class) & (y_test < severity_class)
            fp_count = fp_mask.sum()
            total_predicted = (y_pred == severity_class).sum()
            
            if total_predicted > 0:
                fp_rate = fp_count / total_predicted * 100
                print(f"\n{severity_name.upper()}:")
                print(f"  False Positives: {fp_count} / {total_predicted} ({fp_rate:.2f}%)")
                print(f"  Precision: {precision_score(y_test == severity_class, y_pred == severity_class):.4f}")
        
    def save_model(self):
        """Save trained model and feature extractor"""
        print(f"\nSaving model to: {self.model_path}")
        
        # Create models directory if it doesn't exist
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model and feature extractor together
        model_data = {
            'model': self.model,
            'feature_extractor': self.feature_extractor,
            'metrics': self.training_metrics,
            'severity_names': self.severity_names
        }
        
        joblib.dump(model_data, self.model_path)
        print("Model saved successfully!")
        
        # Save metrics as JSON
        metrics_path = self.model_path.replace('.joblib', '_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.training_metrics, f, indent=2)
        print(f"Metrics saved to: {metrics_path}")
    
    @staticmethod
    def load_model(model_path: str):
        """Load trained model"""
        print(f"Loading model from: {model_path}")
        model_data = joblib.load(model_path)
        
        trainer = SOCModelTrainer(model_path)
        trainer.model = model_data['model']
        trainer.feature_extractor = model_data['feature_extractor']
        trainer.training_metrics = model_data.get('metrics', {})
        trainer.severity_names = model_data.get('severity_names', trainer.severity_names)
        
        print("Model loaded successfully!")
        return trainer


def main():
    """Main training pipeline"""
    print("="*80)
    print(" AI SOC HELPER - MODEL TRAINING")
    print("="*80)
    
    # Initialize trainer
    trainer = SOCModelTrainer(model_path="models/soc_xgboost_model.joblib")
    
    # Load data (use full dataset or sample for faster training)
    df = trainer.load_data(
        "data/processed/advanced_siem_dataset_preprocessed.parquet",
        sample_size=None  # Use None for full dataset, or 50000 for faster training
    )
    
    # Prepare data
    X_train, X_test, y_train, y_test = trainer.prepare_data(df, test_size=0.2)
    
    # Train model
    trainer.train_model(X_train, y_train, X_test, y_test)
    
    # Evaluate
    metrics = trainer.evaluate_model(X_test, y_test)
    
    # Analyze false positives
    trainer.analyze_false_positives(X_test, y_test)
    
    # Save model
    trainer.save_model()
    
    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETE")
    print("="*80)
    print(f"\nModel saved to: {trainer.model_path}")
    print(f"Overall F1 Score: {metrics['f1_score']:.4f}")
    print(f"Overall Precision: {metrics['precision']:.4f}")
    print("\nModel ready for deployment!")


if __name__ == "__main__":
    main()
