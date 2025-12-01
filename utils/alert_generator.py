"""
Alert Generator and Severity Scorer for AI SOC Helper
Converts model predictions into actionable security alerts
"""

import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime


class AlertGenerator:
    """Generate security alerts from model predictions with severity scoring"""
    
    def __init__(self, confidence_thresholds: Dict[str, float] = None):
        """
        Initialize alert generator
        
        Args:
            confidence_thresholds: Minimum confidence for each severity level
                                  Higher thresholds = fewer false positives
        """
        self.severity_names = ['info', 'low', 'medium', 'high', 'critical', 'emergency']
        self.severity_scores = {
            'info': 1,
            'low': 2,
            'medium': 3,
            'high': 4,
            'critical': 5,
            'emergency': 6
        }
        
        # Default confidence thresholds (tuned to reduce false positives)
        self.confidence_thresholds = confidence_thresholds or {
            'info': 0.40,
            'low': 0.45,
            'medium': 0.50,
            'high': 0.60,      # Higher threshold for critical alerts
            'critical': 0.70,   # Even higher to reduce false positives
            'emergency': 0.80   # Very high threshold for emergency
        }
        
    def predict_severity(self, model, features: np.ndarray) -> Tuple[List[str], List[float], List[Dict]]:
        """
        Predict severity with confidence scores
        
        Returns:
            - predicted_severities: List of severity levels
            - confidence_scores: List of confidence values
            - full_probabilities: List of probability distributions
        """
        # Get predictions and probabilities
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)
        
        predicted_severities = []
        confidence_scores = []
        full_probabilities = []
        
        for pred, probs in zip(predictions, probabilities):
            severity = self.severity_names[int(pred)]
            confidence = float(probs[int(pred)])
            
            # Store probability distribution
            prob_dict = {
                severity_name: float(prob) 
                for severity_name, prob in zip(self.severity_names, probs)
            }
            
            predicted_severities.append(severity)
            confidence_scores.append(confidence)
            full_probabilities.append(prob_dict)
        
        return predicted_severities, confidence_scores, full_probabilities
    
    def apply_confidence_filter(self, severity: str, confidence: float) -> Tuple[bool, str]:
        """
        Filter predictions based on confidence thresholds
        Returns: (should_alert, filtered_severity)
        """
        threshold = self.confidence_thresholds.get(severity, 0.5)
        
        if confidence >= threshold:
            return True, severity
        else:
            # If confidence is too low, downgrade or suppress alert
            if severity in ['critical', 'emergency', 'high']:
                # Downgrade high-severity alerts with low confidence
                return True, 'medium'
            elif severity == 'medium':
                return True, 'low'
            else:
                # Suppress low-severity alerts with low confidence
                return False, None
    
    def generate_alert(self, 
                      log_data: Dict, 
                      predicted_severity: str, 
                      confidence: float,
                      probabilities: Dict) -> Dict:
        """
        Generate a formatted alert with all relevant information
        """
        alert = {
            'alert_id': f"ALERT-{datetime.now().strftime('%Y%m%d%H%M%S')}-{hash(str(log_data)) % 10000:04d}",
            'timestamp': datetime.now().isoformat(),
            'severity': predicted_severity,
            'severity_score': self.severity_scores[predicted_severity],
            'confidence': round(confidence, 4),
            'log_summary': {
                'event_id': log_data.get('event_id'),
                'event_type': log_data.get('event_type'),
                'source': log_data.get('source'),
                'user': log_data.get('user'),
                'action': log_data.get('action'),
                'timestamp': log_data.get('timestamp')
            },
            'prediction_details': {
                'model_prediction': predicted_severity,
                'confidence_score': round(confidence, 4),
                'all_probabilities': {k: round(v, 4) for k, v in probabilities.items()},
                'threshold_used': self.confidence_thresholds[predicted_severity]
            },
            'recommended_action': self._get_recommended_action(predicted_severity, confidence),
            'false_positive_likelihood': self._estimate_false_positive_risk(predicted_severity, confidence)
        }
        
        # Add network details if available
        if log_data.get('src_ip') or log_data.get('dst_ip'):
            alert['network_details'] = {
                'src_ip': log_data.get('src_ip'),
                'dst_ip': log_data.get('dst_ip'),
                'src_port': log_data.get('src_port'),
                'dst_port': log_data.get('dst_port'),
                'protocol': log_data.get('protocol')
            }
        
        # Add alert type if available
        if log_data.get('alert_type') and log_data.get('alert_type') != 'None':
            alert['attack_type'] = log_data.get('alert_type')
        
        return alert
    
    def _get_recommended_action(self, severity: str, confidence: float) -> str:
        """Get recommended action based on severity and confidence"""
        if severity == 'emergency':
            return "IMMEDIATE ACTION REQUIRED: Escalate to incident response team immediately"
        elif severity == 'critical':
            if confidence >= 0.80:
                return "HIGH PRIORITY: Investigate immediately and contain if confirmed"
            else:
                return "Investigate promptly. Verify threat before containment"
        elif severity == 'high':
            if confidence >= 0.70:
                return "Investigate within 1 hour. Monitor related activity"
            else:
                return "Review and correlate with other events before escalation"
        elif severity == 'medium':
            return "Investigate within 24 hours. Document findings"
        elif severity == 'low':
            return "Review during regular analysis. Log for future reference"
        else:  # info
            return "Informational only. No immediate action required"
    
    def _estimate_false_positive_risk(self, severity: str, confidence: float) -> str:
        """Estimate likelihood of false positive"""
        threshold = self.confidence_thresholds[severity]
        
        if confidence >= threshold + 0.20:
            return "Low"
        elif confidence >= threshold + 0.10:
            return "Medium-Low"
        elif confidence >= threshold:
            return "Medium"
        else:
            return "Medium-High"
    
    def batch_generate_alerts(self, 
                             model, 
                             log_data_list: List[Dict], 
                             features: np.ndarray,
                             filter_by_confidence: bool = True) -> List[Dict]:
        """
        Generate alerts for a batch of logs
        
        Args:
            model: Trained model
            log_data_list: List of original log dictionaries
            features: Feature matrix for prediction
            filter_by_confidence: If True, filter out low-confidence alerts
        
        Returns:
            List of alert dictionaries
        """
        # Get predictions
        severities, confidences, probabilities = self.predict_severity(model, features)
        
        alerts = []
        
        for log_data, severity, confidence, probs in zip(
            log_data_list, severities, confidences, probabilities
        ):
            # Apply confidence filtering
            if filter_by_confidence:
                should_alert, filtered_severity = self.apply_confidence_filter(severity, confidence)
                
                if not should_alert:
                    continue  # Skip this alert
                
                if filtered_severity and filtered_severity != severity:
                    # Alert was downgraded
                    severity = filtered_severity
                    confidence = probs[severity]  # Update confidence to match new severity
            
            # Generate alert
            alert = self.generate_alert(log_data, severity, confidence, probs)
            alerts.append(alert)
        
        return alerts
    
    def get_summary_statistics(self, alerts: List[Dict]) -> Dict:
        """Get summary statistics for generated alerts"""
        if not alerts:
            return {
                'total_alerts': 0,
                'by_severity': {},
                'average_confidence': 0,
                'high_priority_count': 0
            }
        
        severity_counts = {}
        confidences = []
        high_priority = 0
        
        for alert in alerts:
            severity = alert['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            confidences.append(alert['confidence'])
            
            if severity in ['critical', 'emergency', 'high']:
                high_priority += 1
        
        return {
            'total_alerts': len(alerts),
            'by_severity': severity_counts,
            'average_confidence': round(np.mean(confidences), 4) if confidences else 0,
            'high_priority_count': high_priority,
            'high_priority_percentage': round(high_priority / len(alerts) * 100, 2)
        }


# Example usage
if __name__ == "__main__":
    print("Alert Generator Module")
    print("This module is imported by the API for generating alerts")
    
    # Example alert generation
    generator = AlertGenerator()
    
    print("\nConfidence Thresholds:")
    for severity, threshold in generator.confidence_thresholds.items():
        print(f"  {severity:12s}: {threshold:.2f}")
    
    print("\nRecommended actions are tuned to reduce false positive investigations")
