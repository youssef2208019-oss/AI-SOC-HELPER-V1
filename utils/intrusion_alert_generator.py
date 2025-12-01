"""
Alert Generator for Network Intrusion Detection
Generates actionable security alerts with severity levels and recommendations
"""

import numpy as np
from typing import Dict, List, Any


class IntrusionAlertGenerator:
    """Generate security alerts from intrusion detection predictions"""
    
    def __init__(self):
        # Severity thresholds based on attack probability
        self.severity_thresholds = {
            'critical': 0.95,    # Very high confidence attack
            'high': 0.85,        # High confidence attack
            'medium': 0.70,      # Moderate confidence attack
            'low': 0.50,         # Low confidence attack
            'info': 0.30         # Suspicious activity
        }
        
        # Attack type severity mapping (can be customized)
        self.attack_severity_map = {
            'Backdoor': 'critical',
            'Exploits': 'critical',
            'DoS': 'high',
            'Reconnaissance': 'medium',
            'Analysis': 'medium',
            'Fuzzers': 'low',
            'Shellcode': 'critical',
            'Worms': 'critical',
            'Generic': 'medium'
        }
    
    def calculate_risk_score(self, attack_probability: float, features: Dict[str, Any]) -> float:
        """Calculate overall risk score (0-100)"""
        base_score = attack_probability * 70  # Base score from model prediction
        
        # Add bonus points for high-risk indicators
        bonus = 0
        
        # High packet rates
        if features.get('rate', 0) > 1000:
            bonus += 10
        
        # Large data transfer
        if features.get('sbytes', 0) > 100000 or features.get('dbytes', 0) > 100000:
            bonus += 10
        
        # Connection state anomalies
        if features.get('state', '') in ['REQ', 'RST']:
            bonus += 5
        
        # TTL anomalies
        if features.get('sttl', 0) < 32 or features.get('dttl', 0) < 32:
            bonus += 5
        
        return min(100, base_score + bonus)
    
    def determine_severity(self, attack_probability: float, attack_type: str = None) -> str:
        """Determine alert severity level"""
        # If attack type is known, use severity map
        if attack_type and attack_type in self.attack_severity_map:
            type_severity = self.attack_severity_map[attack_type]
            
            # Override only if probability also indicates high severity
            if attack_probability >= self.severity_thresholds['high']:
                return max(type_severity, 'high', key=lambda x: list(self.severity_thresholds.keys()).index(x))
            return type_severity
        
        # Otherwise use probability-based severity
        if attack_probability >= self.severity_thresholds['critical']:
            return 'critical'
        elif attack_probability >= self.severity_thresholds['high']:
            return 'high'
        elif attack_probability >= self.severity_thresholds['medium']:
            return 'medium'
        elif attack_probability >= self.severity_thresholds['low']:
            return 'low'
        else:
            return 'info'
    
    def get_recommended_action(self, severity: str, attack_probability: float) -> str:
        """Get recommended SOC analyst action"""
        actions = {
            'critical': 'IMMEDIATE ACTION REQUIRED: Block source IP, isolate affected systems, initiate incident response',
            'high': 'HIGH PRIORITY: Investigate immediately, consider blocking source, alert security team',
            'medium': 'MEDIUM PRIORITY: Review activity logs, monitor for patterns, prepare blocking rules',
            'low': 'LOW PRIORITY: Log for analysis, monitor for escalation, review during next shift',
            'info': 'INFORMATIONAL: Log activity, no immediate action required unless part of larger pattern'
        }
        return actions.get(severity, 'Review and assess')
    
    def estimate_false_positive_likelihood(self, attack_probability: float, features: Dict[str, Any]) -> str:
        """Estimate likelihood this is a false positive"""
        # High confidence predictions are less likely to be false positives
        if attack_probability >= 0.95:
            return 'Very Low (<5%)'
        elif attack_probability >= 0.85:
            return 'Low (5-15%)'
        elif attack_probability >= 0.70:
            return 'Moderate (15-30%)'
        elif attack_probability >= 0.50:
            return 'High (30-50%)'
        else:
            return 'Very High (>50%)'
    
    def generate_alert(self, prediction: int, probability: float, features: Dict[str, Any], 
                      attack_type: str = None) -> Dict[str, Any]:
        """Generate a complete security alert"""
        
        # Only generate alerts for predicted attacks
        if prediction == 0:  # Normal traffic
            return {
                'is_alert': False,
                'prediction': 'Normal',
                'probability': float(probability),
                'severity': 'none',
                'message': 'Normal network traffic detected - no action required'
            }
        
        # Calculate attack probability (probability of class 1)
        attack_prob = float(probability)
        
        # Determine severity
        severity = self.determine_severity(attack_prob, attack_type)
        
        # Calculate risk score
        risk_score = self.calculate_risk_score(attack_prob, features)
        
        # Generate alert
        alert = {
            'is_alert': True,
            'prediction': 'Attack',
            'attack_type': attack_type if attack_type else 'Unknown',
            'probability': attack_prob,
            'confidence': f"{attack_prob*100:.2f}%",
            'severity': severity,
            'risk_score': round(risk_score, 2),
            'recommended_action': self.get_recommended_action(severity, attack_prob),
            'false_positive_likelihood': self.estimate_false_positive_likelihood(attack_prob, features),
            'message': self._generate_alert_message(severity, attack_prob, attack_type),
            'timestamp': None,  # Will be set by API
            'key_indicators': self._extract_key_indicators(features)
        }
        
        return alert
    
    def _generate_alert_message(self, severity: str, probability: float, attack_type: str = None) -> str:
        """Generate human-readable alert message"""
        attack_desc = f"{attack_type} attack" if attack_type else "Network intrusion"
        
        messages = {
            'critical': f"CRITICAL: {attack_desc} detected with {probability*100:.1f}% confidence. Immediate response required!",
            'high': f"HIGH: {attack_desc} detected with {probability*100:.1f}% confidence. Investigate immediately.",
            'medium': f"MEDIUM: Potential {attack_desc} detected ({probability*100:.1f}% confidence). Review activity logs.",
            'low': f"LOW: Suspicious activity resembling {attack_desc} ({probability*100:.1f}% confidence). Monitor for patterns.",
            'info': f"INFO: Anomalous behavior detected ({probability*100:.1f}% confidence). Log for analysis."
        }
        
        return messages.get(severity, f"Network anomaly detected ({probability*100:.1f}% confidence)")
    
    def _extract_key_indicators(self, features: Dict[str, Any]) -> List[str]:
        """Extract key indicators of compromise from features"""
        indicators = []
        
        # TTL anomalies
        if features.get('sttl', 0) < 32:
            indicators.append(f"Abnormal source TTL: {features.get('sttl')}")
        if features.get('dttl', 0) < 32:
            indicators.append(f"Abnormal destination TTL: {features.get('dttl')}")
        
        # High traffic volume
        if features.get('rate', 0) > 1000:
            indicators.append(f"High packet rate: {features.get('rate'):.0f} pkt/s")
        
        # Large data transfers
        if features.get('sbytes', 0) > 100000:
            indicators.append(f"Large outbound transfer: {features.get('sbytes'):,.0f} bytes")
        if features.get('dbytes', 0) > 100000:
            indicators.append(f"Large inbound transfer: {features.get('dbytes'):,.0f} bytes")
        
        # Connection state issues
        suspicious_states = ['REQ', 'RST', 'RSTO', 'RSTR']
        if features.get('state', '') in suspicious_states:
            indicators.append(f"Suspicious connection state: {features.get('state')}")
        
        # Protocol anomalies
        if features.get('proto', '') in ['igmp', 'icmp', 'unas']:
            indicators.append(f"Unusual protocol: {features.get('proto')}")
        
        return indicators[:5]  # Return top 5 indicators
    
    def batch_generate_alerts(self, predictions: np.ndarray, probabilities: np.ndarray, 
                              features_list: List[Dict[str, Any]], 
                              attack_types: List[str] = None) -> List[Dict[str, Any]]:
        """Generate alerts for multiple predictions"""
        alerts = []
        
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            attack_type = attack_types[i] if attack_types else None
            features = features_list[i] if i < len(features_list) else {}
            
            # Get probability of attack class (class 1)
            attack_prob = prob[1] if len(prob) > 1 else prob
            
            alert = self.generate_alert(pred, attack_prob, features, attack_type)
            alerts.append(alert)
        
        return alerts
    
    def filter_alerts_by_severity(self, alerts: List[Dict[str, Any]], 
                                  min_severity: str = 'low') -> List[Dict[str, Any]]:
        """Filter alerts by minimum severity level"""
        severity_order = ['info', 'low', 'medium', 'high', 'critical']
        min_level = severity_order.index(min_severity)
        
        return [
            alert for alert in alerts 
            if alert.get('is_alert', False) and 
            severity_order.index(alert.get('severity', 'info')) >= min_level
        ]
