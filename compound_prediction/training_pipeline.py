import os
import pandas as pd
import numpy as np
import fastf1
import joblib
import warnings
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)

# Constants
CACHE_DIR = "cache"
MODEL_PATH = "xgb_model.joblib"
ENCODER_PATH = "label_encoder.joblib"

# Ensure cache directory exists
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)
    print(f"Created cache directory: {CACHE_DIR}")

# Enable FastF1 cache
fastf1.Cache.enable_cache(CACHE_DIR)


def fetch_and_preprocess_combined_data(gp_name, years):
    """
    Fetches and preprocesses data for multiple years of a specific Grand Prix.
    
    Args:
        gp_name (str): Name of the Grand Prix (e.g., 'Silverstone', 'British Grand Prix')
        years (list): List of years to fetch data for
    
    Returns:
        pd.DataFrame: Combined preprocessed data from all years
    """
    try:
        all_races_data = []
        
        for year in years:
            print(f"Fetching data for {year} {gp_name}...")
            
            try:
                # Get session data
                session = fastf1.get_session(year, gp_name, 'R')
                session.load()
                
                # Extract data
                laps_data = session.laps
                weather_data = session.weather_data
                
                # Preprocess data for this year
                preprocessed_data = preprocess_for_tire_compound_prediction(laps_data, weather_data, year)
                
                if preprocessed_data is not None and not preprocessed_data.empty:
                    all_races_data.append(preprocessed_data)
                    print(f"Successfully processed {len(preprocessed_data)} pit stops from {year}")
                else:
                    print(f"Warning: No pit stop data found for {year} {gp_name}")
                    
            except Exception as e:
                print(f"Warning: Could not fetch data for {year} {gp_name}: {str(e)}")
                continue
        
        if not all_races_data:
            raise ValueError(f"No data could be fetched for {gp_name} in the specified years")
        
        # Combine all years' data
        final_data = pd.concat(all_races_data, ignore_index=True)
        print(f"Total combined data: {len(final_data)} pit stops from {len(all_races_data)} years")
        
        return final_data
        
    except Exception as e:
        raise Exception(f"Error fetching and preprocessing data: {str(e)}")


def preprocess_for_tire_compound_prediction(laps, weather, year):
    """
    Prepares a dataset for predicting the tire compound to use during a pit stop.
    
    Args:
        laps (pd.DataFrame): Laps data from FastF1
        weather (pd.DataFrame): Weather data from FastF1
        year (int): Year of the race
    
    Returns:
        pd.DataFrame: Preprocessed data ready for training
    """
    try:
        laps_copy = laps.copy()
        weather_copy = weather.copy()
        
        # Preprocess Laps Data
        laps_copy['Pitted'] = laps_copy['PitInTime'].notna()
        laps_copy.dropna(subset=['LapTime'], inplace=True)
        laps_copy['TyreLife'] = laps_copy['TyreLife'].fillna(0)
        laps_copy['FreshTyre'] = laps_copy['FreshTyre'].astype(int)
        
        # Preprocess Weather Data
        weather_copy['Time'] = pd.to_timedelta(weather_copy['Time'])
        weather_copy['Rainfall'] = weather_copy['Rainfall'].fillna(False).astype(int)
        weather_copy['TrackTemp'] = weather_copy['TrackTemp'].ffill()
        
        # Align Weather Data with Laps Data
        aligned_data = pd.merge_asof(
            laps_copy.sort_values('Time'),
            weather_copy.sort_values('Time'),
            on='Time',
            direction='nearest'
        )
        
        # Get pit stops laps
        pit_stops_laps = aligned_data[aligned_data['Pitted'] == 1].copy()
        
        # Calculate NewCompound (the tire used in the lap after the pit stop)
        new_compounds = []
        for index in pit_stops_laps.index:
            try:
                # Get the compound used in the next lap (after pit stop)
                next_lap_idx = aligned_data.index[aligned_data.index.get_loc(index) + 1]
                new_compounds.append(aligned_data.loc[next_lap_idx, 'Compound'])
            except (KeyError, IndexError):
                new_compounds.append(None)
        
        pit_stops_laps['NewCompound'] = new_compounds
        
        # Select features and target
        features_and_target = pit_stops_laps[[
            'LapNumber', 'Position', 'TyreLife', 'FreshTyre',
            'AirTemp', 'TrackTemp', 'Rainfall', 'NewCompound'
        ]].dropna()
        
        # Add year for reference
        features_and_target['Year'] = year
        
        return features_and_target
        
    except Exception as e:
        raise Exception(f"Error preprocessing data: {str(e)}")


def train_and_save_model(gp_name, years):
    """
    Trains an XGBoost Classifier and saves it to disk along with the LabelEncoder.
    
    Args:
        gp_name (str): Name of the Grand Prix
        years (list): List of years to train on
    
    Returns:
        tuple: (accuracy, data_size)
    """
    try:
        # Fetch and preprocess data
        print(f"Fetching and preprocessing data for {gp_name}...")
        combined_data = fetch_and_preprocess_combined_data(gp_name, years)
        
        # Prepare features and target
        features = ['LapNumber', 'Position', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
        X = combined_data[features].fillna(0)
        y = combined_data['NewCompound']
        
        # Check if we have enough data
        if len(X) < 10:
            raise ValueError("Insufficient data for training. Need at least 10 samples.")
        
        # Encode target variable
        print("Encoding target variable...")
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # Split data (80/20)
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
        
        # Train XGBoost Classifier with fixed hyperparameters
        print("Training XGBoost model...")
        xgb_model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            objective='multi:softmax',
            eval_metric='mlogloss',
            use_label_encoder=False,
            random_state=42
        )
        
        xgb_model.fit(X_train, y_train)
        
        # Calculate accuracy
        y_pred = xgb_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Save model and encoder
        print(f"Saving model to {MODEL_PATH}...")
        joblib.dump(xgb_model, MODEL_PATH)
        
        print(f"Saving label encoder to {ENCODER_PATH}...")
        joblib.dump(le, ENCODER_PATH)
        
        print(f"Model trained and saved successfully!")
        print(f"Training accuracy: {accuracy:.4f}")
        print(f"Dataset size: {len(combined_data)} samples")
        print(f"Classes: {le.classes_.tolist()}")
        
        return accuracy, len(combined_data)
        
    except Exception as e:
        raise Exception(f"Error training model: {str(e)}")


def predict_compound(new_data):
    """
    Predicts tire compound recommendation using the trained model.
    
    Args:
        new_data (dict): Dictionary with feature values
    
    Returns:
        str: Predicted compound name (e.g., 'SOFT', 'MEDIUM', 'HARD')
    """
    try:
        # Check if model exists
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("No trained model found. Please train the model first.")
        
        if not os.path.exists(ENCODER_PATH):
            raise FileNotFoundError("No label encoder found. Please train the model first.")
        
        # Load model and encoder
        xgb_model = joblib.load(MODEL_PATH)
        le = joblib.load(ENCODER_PATH)
        
        # Prepare input data
        feature_order = ['LapNumber', 'Position', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
        input_values = [new_data.get(feature, 0) for feature in feature_order]
        input_df = pd.DataFrame([input_values], columns=feature_order)
        
        # Make prediction
        prediction_encoded = xgb_model.predict(input_df)[0]
        
        # Decode prediction
        prediction_decoded = le.inverse_transform([prediction_encoded])[0]
        
        return prediction_decoded
        
    except Exception as e:
        raise Exception(f"Error making prediction: {str(e)}")


# Main execution block for testing
if __name__ == '__main__':
    # Test the pipeline
    try:
        # Test data fetching and preprocessing
        test_years = [2020, 2021, 2022]
        test_gp = 'Silverstone'
        
        print("Testing data fetching and preprocessing...")
        data = fetch_and_preprocess_combined_data(test_gp, test_years)
        
        # Test model training
        print("Testing model training...")
        accuracy, data_size = train_and_save_model(test_gp, test_years)
        
        # Test prediction
        print("Testing prediction...")
        test_input = {
            'LapNumber': 30,
            'Position': 5,
            'TyreLife': 15,
            'FreshTyre': 0,
            'AirTemp': 22.5,
            'TrackTemp': 35.0,
            'Rainfall': 0
        }
        
        prediction = predict_compound(test_input)
        print(f"Prediction result: {prediction}")
        
    except Exception as e:
        print(f"Test failed: {str(e)}")
