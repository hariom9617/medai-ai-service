import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from typing import Dict, List
import random


# Global model and scaler (singleton pattern)
model = None
scaler = None
feature_columns = [
    "miss_rate_7d", "miss_rate_30d", "delay_mean", "streak_current", 
    "streak_broken_count", "time_of_day_risk", "day_of_week_risk"
]


def generate_synthetic_data(n_samples: int = 500) -> pd.DataFrame:
    """Generate synthetic training data for the logistic regression model."""
    np.random.seed(42)
    random.seed(42)
    
    data = []
    for _ in range(n_samples):
        # Generate realistic feature values
        miss_rate_7d = np.random.beta(2, 5)  # Beta distribution for rates
        miss_rate_30d = np.random.beta(2, 5)
        delay_mean = np.random.exponential(15)  # Exponential for delays
        streak_current = np.random.poisson(3)  # Poisson for streak counts
        streak_broken_count = np.random.poisson(2)
        time_of_day_risk = np.random.beta(1, 3)
        day_of_week_risk = np.random.beta(1, 3)
        
        # Add some correlation between features
        if miss_rate_7d > 0.3:
            miss_rate_30d = max(miss_rate_30d, miss_rate_7d * 0.8)
            streak_current = min(streak_current, 2)
        
        # Determine risk label based on rules
        high_risk = (
            miss_rate_7d > 0.3 or 
            streak_current == 0 or 
            miss_rate_30d > 0.25
        )
        
        # Add some noise to make it more realistic
        if high_risk and random.random() < 0.1:  # 10% chance to flip
            high_risk = False
        elif not high_risk and random.random() < 0.05:  # 5% chance to flip
            high_risk = True
        
        label = 1 if high_risk else 0
        
        data.append({
            "miss_rate_7d": miss_rate_7d,
            "miss_rate_30d": miss_rate_30d,
            "delay_mean": delay_mean,
            "streak_current": streak_current,
            "streak_broken_count": streak_broken_count,
            "time_of_day_risk": time_of_day_risk,
            "day_of_week_risk": day_of_week_risk,
            "label": label
        })
    
    return pd.DataFrame(data)


def train_model():
    """Train the logistic regression model on synthetic data."""
    global model, scaler
    
    # Generate synthetic data
    df = generate_synthetic_data(500)
    
    # Prepare features and target
    X = df[feature_columns].values
    y = df["label"].values
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train logistic regression
    model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    model.fit(X_scaled, y)
    
    print(f"Model trained on {len(df)} synthetic samples")
    print(f"Training accuracy: {model.score(X_scaled, y):.3f}")


def predict(features: Dict) -> Dict:
    """
    Make prediction using the trained model.
    
    Args:
        features: Dictionary containing patient features
        
    Returns:
        Dictionary with prediction results
    """
    global model, scaler, feature_columns
    
    if model is None or scaler is None:
        raise ValueError("Model not trained. Call train_model() first.")
    
    # Extract features in correct order
    feature_values = []
    for col in feature_columns:
        # Convert camelCase to snake_case for feature mapping
        snake_col = col
        if col == "miss_rate_7d":
            feature_values.append(features.get("missRate7d", 0.0))
        elif col == "miss_rate_30d":
            feature_values.append(features.get("missRate30d", 0.0))
        elif col == "delay_mean":
            feature_values.append(features.get("delayMean", 0.0))
        elif col == "streak_current":
            feature_values.append(features.get("streakCurrent", 0))
        elif col == "streak_broken_count":
            feature_values.append(features.get("streakBrokenCount", 0))
        elif col == "time_of_day_risk":
            feature_values.append(features.get("timeOfDayRisk", 0.0))
        elif col == "day_of_week_risk":
            feature_values.append(features.get("dayOfWeekRisk", 0.0))
    
    # Scale features
    X = np.array(feature_values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    
    # Get prediction probabilities
    risk_score = float(model.predict_proba(X_scaled)[0, 1])
    
    # Determine risk level
    if risk_score < 0.4:
        risk_level = "low"
    elif risk_score < 0.7:
        risk_level = "medium"
    else:
        risk_level = "high"
    
    # Generate top factors
    top_factors = []
    miss_rate_7d = features.get("missRate7d", 0.0)
    miss_rate_30d = features.get("missRate30d", 0.0)
    delay_mean = features.get("delayMean", 0.0)
    streak_current = features.get("streakCurrent", 0)
    time_of_day_risk = features.get("timeOfDayRisk", 0.0)
    day_of_week_risk = features.get("dayOfWeekRisk", 0.0)
    
    if miss_rate_7d > 0.3:
        top_factors.append("High miss rate this week")
    if streak_current == 0:
        top_factors.append("No current streak — last dose was missed")
    if delay_mean > 20:
        top_factors.append("Consistently taking doses late")
    if time_of_day_risk > 0.5:
        top_factors.append("Evening doses frequently missed")
    if day_of_week_risk > 0.5:
        top_factors.append("Weekend doses frequently missed")
    if miss_rate_30d > 0.25:
        top_factors.append("Poor adherence over past month")
    
    if not top_factors:
        top_factors.append("Adherence looks good")
    
    return {
        "riskScore": risk_score,
        "riskLevel": risk_level,
        "topFactors": top_factors,
        "modelType": "logistic_regression"
    }


# Initialize model on module import
train_model()
