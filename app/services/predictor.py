from datetime import datetime
from typing import Dict, Any, List
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from .features import compute_features
from .classifier import predict


async def get_prediction(patient_id: str, db: AsyncIOMotorDatabase) -> Dict[str, Any]:
    """
    Get prediction for a specific patient.
    
    Args:
        patient_id: Patient ID as string
        db: MongoDB database instance
        
    Returns:
        Dictionary with prediction results
    """
    try:
        # Validate patient_id format
        ObjectId(patient_id)
    except:
        # Invalid ObjectId format - return safe default prediction
        return {
            "patientId": patient_id,
            "riskScore": 0.3,
            "riskLevel": "low",
            "topFactors": ["Invalid patient ID format"],
            "insightText": "Unable to process patient data due to invalid ID format.",
            "features": {},
            "modelType": "logistic_regression"
        }
    
    # Compute features
    features = await compute_features(patient_id, db)
    
    # Handle insufficient data
    if features["totalLogs30d"] < 3:
        return {
            "patientId": patient_id,
            "riskScore": 0.4,
            "riskLevel": "medium",
            "topFactors": ["Insufficient data for accurate prediction"],
            "insightText": "Not enough medication data available to make a reliable prediction.",
            "features": features,
            "modelType": "logistic_regression"
        }
    
    # Get prediction from classifier
    prediction = predict(features)
    
    # Generate insight text based on risk level
    risk_level = prediction["riskLevel"]
    if risk_level == "high":
        insight_text = "High risk detected. Patient has shown irregular adherence patterns recently."
    elif risk_level == "medium":
        insight_text = "Moderate adherence risk. Some missed doses detected in recent history."
    else:
        insight_text = "Adherence looks good. Patient is maintaining a consistent medication routine."
    
    # Merge and return results
    return {
        "patientId": patient_id,
        "riskScore": prediction["riskScore"],
        "riskLevel": prediction["riskLevel"],
        "topFactors": prediction["topFactors"],
        "insightText": insight_text,
        "features": features,
        "modelType": prediction["modelType"]
    }


async def get_batch_predictions(db: AsyncIOMotorDatabase) -> Dict[str, Any]:
    """
    Get predictions for all patients with dose logs.
    
    Args:
        db: MongoDB database instance
        
    Returns:
        Dictionary with batch prediction results
    """
    # Get distinct patient IDs from dose_logs collection
    dose_logs_collection = db["dose_logs"]
    pipeline = [
        {"$group": {"_id": "$patientId"}},
        {"$sort": {"_id": 1}}
    ]
    
    cursor = dose_logs_collection.aggregate(pipeline)
    patient_docs = await cursor.to_list(length=None)
    
    # Extract patient IDs as strings
    patient_ids = [str(doc["_id"]) for doc in patient_docs]
    
    # Get predictions for each patient
    predictions = []
    high_risk_count = 0
    
    for patient_id in patient_ids:
        try:
            prediction = await get_prediction(patient_id, db)
            predictions.append(prediction)
            
            if prediction["riskLevel"] == "high":
                high_risk_count += 1
                
        except Exception as e:
            # Log error but continue with other patients
            print(f"Error processing patient {patient_id}: {str(e)}")
            continue
    
    return {
        "predictions": predictions,
        "total": len(predictions),
        "highRiskCount": high_risk_count,
        "processedAt": datetime.utcnow()
    }
