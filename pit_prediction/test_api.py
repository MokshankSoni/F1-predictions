#!/usr/bin/env python3
"""
Test script for the F1 Pit Stop Prediction API
"""

import requests
import json
import time

API_BASE_URL = "http://localhost:5000"

def test_health_check():
    """Test the health check endpoint"""
    print("Testing health check...")
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        print(f"Health check status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_model_status():
    """Test the model status endpoint"""
    print("\nTesting model status...")
    try:
        response = requests.get(f"{API_BASE_URL}/model-status")
        print(f"Model status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Model status check failed: {e}")
        return False

def test_training():
    """Test the training endpoint"""
    print("\nTesting model training...")
    try:
        training_data = {
            "gp": "Baku",
            "years": [2021]
        }
        
        response = requests.post(
            f"{API_BASE_URL}/train",
            json=training_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"Training status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Training failed: {e}")
        return False

def test_prediction():
    """Test the prediction endpoint"""
    print("\nTesting prediction...")
    try:
        prediction_data = {
            "LapNumber": 45,
            "TyreLife": 15,
            "FreshTyre": 1,
            "AirTemp": 22.5,
            "TrackTemp": 17.6,
            "Rainfall": 0
        }
        
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=prediction_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"Prediction status: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Prediction failed: {e}")
        return False

def test_error_handling():
    """Test error handling"""
    print("\nTesting error handling...")
    
    # Test invalid training data
    try:
        invalid_training = {
            "gp": "InvalidGP",
            "years": [2025]  # Invalid year
        }
        
        response = requests.post(
            f"{API_BASE_URL}/train",
            json=invalid_training,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"Invalid training status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Invalid training test failed: {e}")
    
    # Test prediction without model
    try:
        # First, delete the model file to test prediction without model
        import os
        if os.path.exists("trained_model.joblib"):
            os.remove("trained_model.joblib")
        
        prediction_data = {
            "LapNumber": 45,
            "TyreLife": 15,
            "FreshTyre": 1,
            "AirTemp": 22.5,
            "TrackTemp": 17.6,
            "Rainfall": 0
        }
        
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=prediction_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"Prediction without model status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Prediction without model test failed: {e}")

def main():
    """Run all tests"""
    print("F1 Pit Stop Prediction API Test Suite")
    print("=" * 50)
    
    # Wait for API to be ready
    print("Waiting for API to be ready...")
    time.sleep(2)
    
    # Run tests
    tests = [
        test_health_check,
        test_model_status,
        test_training,
        test_prediction,
        test_error_handling
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"Test {test.__name__} failed with exception: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Summary:")
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("All tests passed! ✅")
    else:
        print("Some tests failed! ❌")

if __name__ == "__main__":
    main()

