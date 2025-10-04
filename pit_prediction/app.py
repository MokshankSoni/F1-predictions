from flask import Flask, request, jsonify
import os
from training_pipeline import (
    fetch_and_preprocess_combined_data,
    train_and_save_model,
    predict_pitstop,
    MODEL_PATH
)

app = Flask(__name__)


@app.route('/train', methods=['POST'])
def train_model():
    """
    Train endpoint for on-demand model training.
    Expected JSON payload:
    {
        "gp": "Baku",
        "years": [2019, 2020, 2021]
    }
    """
    try:
        # Get JSON payload
        data = request.get_json()
        
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'No JSON payload provided'
            }), 400
        
        # Extract parameters
        gp_name = data.get('gp')
        years = data.get('years')
        
        # Validate parameters
        if not gp_name:
            return jsonify({
                'status': 'error',
                'message': 'GP name is required'
            }), 400
        
        if not years:
            return jsonify({
                'status': 'error',
                'message': 'Years list is required'
            }), 400
        
        if not isinstance(years, list) or len(years) == 0:
            return jsonify({
                'status': 'error',
                'message': 'Years must be a non-empty list'
            }), 400
        
        # Validate year values
        for year in years:
            if not isinstance(year, int) or year < 1950 or year > 2024:
                return jsonify({
                    'status': 'error',
                    'message': f'Invalid year: {year}. Years must be between 1950 and 2024'
                }), 400
        
        print(f"Training model for {gp_name} with years {years}")
        
        # Fetch and preprocess data
        try:
            combined_data = fetch_and_preprocess_combined_data(gp_name, years)
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Failed to fetch data: {str(e)}'
            }), 400
        
        # Train and save model
        try:
            accuracy, data_size = train_and_save_model(combined_data)
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Failed to train model: {str(e)}'
            }), 500
        
        # Return success response
        return jsonify({
            'status': 'success',
            'accuracy': round(accuracy, 4),
            'data_size': data_size,
            'gp': gp_name,
            'years': years
        }), 200
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Unexpected error: {str(e)}'
        }), 500


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict endpoint for pit stop recommendations.
    Expected JSON payload:
    {
        "LapNumber": 45,
        "TyreLife": 15,
        "FreshTyre": 1,
        "AirTemp": 22.5,
        "TrackTemp": 17.6,
        "Rainfall": 0
    }
    """
    try:
        # Check if model exists
        if not os.path.exists(MODEL_PATH):
            return jsonify({
                'status': 'error',
                'message': 'No trained model found. Please train the model first using /train endpoint.',
                'recommendation': None,
                'prediction': None
            }), 404
        
        # Get JSON payload
        data = request.get_json()
        
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'No JSON payload provided'
            }), 400
        
        # Define required features
        required_features = ['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
        
        # Validate required features
        missing_features = [feature for feature in required_features if feature not in data]
        if missing_features:
            return jsonify({
                'status': 'error',
                'message': f'Missing required features: {missing_features}',
                'required_features': required_features
            }), 400
        
        # Extract and validate feature values
        feature_values = {}
        for feature in required_features:
            value = data[feature]
            
            # Type validation
            if feature in ['LapNumber', 'TyreLife', 'FreshTyre', 'Rainfall']:
                if not isinstance(value, (int, float)):
                    return jsonify({
                        'status': 'error',
                        'message': f'{feature} must be a number'
                    }), 400
                feature_values[feature] = int(value)
            else:  # AirTemp, TrackTemp
                if not isinstance(value, (int, float)):
                    return jsonify({
                        'status': 'error',
                        'message': f'{feature} must be a number'
                    }), 400
                feature_values[feature] = float(value)
        
        # Validate value ranges
        if feature_values['LapNumber'] < 1 or feature_values['LapNumber'] > 200:
            return jsonify({
                'status': 'error',
                'message': 'LapNumber must be between 1 and 200'
            }), 400
        
        if feature_values['TyreLife'] < 0 or feature_values['TyreLife'] > 100:
            return jsonify({
                'status': 'error',
                'message': 'TyreLife must be between 0 and 100'
            }), 400
        
        if feature_values['FreshTyre'] not in [0, 1]:
            return jsonify({
                'status': 'error',
                'message': 'FreshTyre must be 0 or 1'
            }), 400
        
        if feature_values['Rainfall'] not in [0, 1]:
            return jsonify({
                'status': 'error',
                'message': 'Rainfall must be 0 or 1'
            }), 400
        
        # Make prediction
        try:
            prediction = predict_pitstop(feature_values)
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Prediction failed: {str(e)}'
            }), 500
        
        # Format response
        recommendation = "Pit Stop Recommended" if prediction else "No Pit Stop Recommended"
        
        return jsonify({
            'status': 'success',
            'recommendation': recommendation,
            'prediction': int(prediction),
            'input_features': feature_values
        }), 200
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Unexpected error: {str(e)}'
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint to verify the API is running.
    """
    return jsonify({
        'status': 'healthy',
        'message': 'F1 Pit Stop Prediction API is running'
    }), 200


@app.route('/model-status', methods=['GET'])
def model_status():
    """
    Check if a trained model exists.
    """
    model_exists = os.path.exists(MODEL_PATH)
    
    return jsonify({
        'model_exists': model_exists,
        'model_path': MODEL_PATH if model_exists else None
    }), 200


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'status': 'error',
        'message': 'Endpoint not found'
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        'status': 'error',
        'message': 'Method not allowed for this endpoint'
    }), 405


if __name__ == '__main__':
    print("Starting F1 Pit Stop Prediction API...")
    print("Available endpoints:")
    print("  POST /train - Train model with GP and years data")
    print("  POST /predict - Get pit stop prediction")
    print("  GET /health - Health check")
    print("  GET /model-status - Check if model exists")
    
    app.run(host='0.0.0.0', port=5000, debug=True)

