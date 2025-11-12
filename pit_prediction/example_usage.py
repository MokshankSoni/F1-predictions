#!/usr/bin/env python3
"""
Example usage of the F1 Pit Stop Prediction API
"""

import requests
import json

API_BASE_URL = "http://localhost:5000"

def train_model_example():
    """Example of training a model"""
    print("=== Training Model Example ===")
    
    training_data = {
        "gp": "British Grand Prix",
        "years": [2020, 2021, 2022, 2023]
    }
    
    print(f"Training model with data: {json.dumps(training_data, indent=2)}")
    
    response = requests.post(
        f"{API_BASE_URL}/train",
        json=training_data,
        headers={"Content-Type": "application/json"}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"✅ Training successful!")
        print(f"   Accuracy: {result['accuracy']}")
        print(f"   Data size: {result['data_size']} samples")
        print(f"   GP: {result['gp']}")
        print(f"   Years: {result['years']}")
    else:
        print(f"❌ Training failed: {response.json()}")

def predict_examples():
    """Examples of making predictions"""
    print("\n=== Prediction Examples ===")
    
    # Example 1: Early race, fresh tyres, good conditions
    scenario_1 = {
        "LapNumber": 10,
        "TyreLife": 5,
        "FreshTyre": 1,
        "AirTemp": 22.0,
        "TrackTemp": 25.0,
        "Rainfall": 0
    }
    
    print("Scenario 1: Early race, fresh tyres, good conditions")
    make_prediction(scenario_1)
    
    # Example 2: Mid race, old tyres, hot track
    scenario_2 = {
        "LapNumber": 35,
        "TyreLife": 25,
        "FreshTyre": 0,
        "AirTemp": 28.0,
        "TrackTemp": 40.0,
        "Rainfall": 0
    }
    
    print("\nScenario 2: Mid race, old tyres, hot track")
    make_prediction(scenario_2)
    
    # Example 3: Late race, raining
    scenario_3 = {
        "LapNumber": 55,
        "TyreLife": 15,
        "FreshTyre": 0,
        "AirTemp": 18.0,
        "TrackTemp": 20.0,
        "Rainfall": 1
    }
    
    print("\nScenario 3: Late race, raining")
    make_prediction(scenario_3)
    
    # Example 4: Very old tyres, high degradation
    scenario_4 = {
        "LapNumber": 42,
        "TyreLife": 35,
        "FreshTyre": 0,
        "AirTemp": 25.0,
        "TrackTemp": 35.0,
        "Rainfall": 0
    }
    
    print("\nScenario 4: Very old tyres, high degradation")
    make_prediction(scenario_4)

def make_prediction(scenario):
    """Make a prediction for a given scenario"""
    print(f"Input: {json.dumps(scenario, indent=2)}")
    
    response = requests.post(
        f"{API_BASE_URL}/predict",
        json=scenario,
        headers={"Content-Type": "application/json"}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"✅ {result['recommendation']}")
        print(f"   Prediction: {result['prediction']}")
    else:
        print(f"❌ Prediction failed: {response.json()}")

def check_api_status():
    """Check API status and model availability"""
    print("=== API Status Check ===")
    
    # Health check
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        if response.status_code == 200:
            print("✅ API is healthy")
        else:
            print("❌ API health check failed")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        return False
    
    # Model status
    try:
        response = requests.get(f"{API_BASE_URL}/model-status")
        if response.status_code == 200:
            result = response.json()
            if result['model_exists']:
                print("✅ Trained model is available")
            else:
                print("⚠️  No trained model found - training required")
                return False
        else:
            print("❌ Model status check failed")
            return False
    except Exception as e:
        print(f"❌ Model status check failed: {e}")
        return False
    
    return True

def main():
    """Main example function"""
    print("F1 Pit Stop Prediction API - Example Usage")
    print("=" * 60)
    
    # Check API status
    if not check_api_status():
        print("\n⚠️  API is not ready or no model is trained.")
        print("Please ensure the API is running and train a model first.")
        return
    
    # Train a model
    train_model_example()
    
    # Make predictions
    predict_examples()
    
    print("\n" + "=" * 60)
    print("Example completed! 🏁")

if __name__ == "__main__":
    main()

