import os
import pandas as pd
import fastf1
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datetime import timedelta

# Constants
CACHE_DIR = "cache"
MODEL_PATH = "trained_model.joblib"

# Ensure cache directory exists
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)
    print(f"Created cache directory: {CACHE_DIR}")


def fetch_and_preprocess_combined_data(gp_name, years):
    """
    Fetches and preprocesses data for multiple years of a specific Grand Prix.
    
    Args:
        gp_name (str): Name of the Grand Prix (e.g., 'Baku', 'British Grand Prix')
        years (list): List of years to fetch data for
    
    Returns:
        pd.DataFrame: Combined preprocessed data from all years
    """
    try:
        # Enable caching
        fastf1.Cache.enable_cache(CACHE_DIR)
        
        combined_data = []
        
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
                preprocessed_data = preprocess_data(laps_data, weather_data)
                combined_data.append(preprocessed_data)
                
                print(f"Successfully processed {len(preprocessed_data)} laps from {year}")
                
            except Exception as e:
                print(f"Warning: Could not fetch data for {year} {gp_name}: {str(e)}")
                continue
        
        if not combined_data:
            raise ValueError(f"No data could be fetched for {gp_name} in the specified years")
        
        # Combine all years' data
        final_data = pd.concat(combined_data, ignore_index=True)
        print(f"Total combined data: {len(final_data)} laps from {len(combined_data)} years")
        
        return final_data
        
    except Exception as e:
        raise Exception(f"Error fetching and preprocessing data: {str(e)}")


def preprocess_data(laps, weather):
    """
    Preprocesses race data by merging laps and weather data.
    
    Args:
        laps (pd.DataFrame): Laps data from FastF1
        weather (pd.DataFrame): Weather data from FastF1
    
    Returns:
        pd.DataFrame: Preprocessed data ready for training
    """
    try:
        # Preprocess Laps Data
        laps = laps.copy()
        laps['PitIn'] = laps['LapStartTime'] + pd.to_timedelta(laps['PitInTime'], unit='s')
        laps['PitOut'] = laps['LapStartTime'] + pd.to_timedelta(laps['PitOutTime'], unit='s')
        laps['Pitted'] = laps['PitInTime'].notna()
        laps['TyreLife'].fillna(0, inplace=True)
        laps['FreshTyre'].fillna(False, inplace=True)
        laps.dropna(subset=['LapTime'], inplace=True)

        # Preprocess Weather Data
        weather = weather.copy()
        weather['Time'] = pd.to_timedelta(weather['Time'])
        weather['Rainfall'].fillna(False, inplace=True)
        weather['Rainfall'] = weather['Rainfall'].astype(int)
        weather['RainPeriod'] = (weather['Rainfall'] != weather['Rainfall'].shift()).cumsum()
        weather[['TrackTemp']] = weather[['TrackTemp']].ffill()

        # Align Weather Data with Laps Data
        cleaned_data = pd.merge_asof(
            laps.sort_values('Time'),
            weather.sort_values('Time'),
            on='Time',
            direction='nearest'
        )

        # Remove columns we do not need for further analysis
        drop_cols = ['DeletedReason']
        if 'DeletedReason' in cleaned_data.columns:
            aligned_data = cleaned_data.drop(columns=drop_cols)
        else:
            aligned_data = cleaned_data

        # Convert boolean columns to integer for model training
        aligned_data['FreshTyre'] = aligned_data['FreshTyre'].astype(int)
        aligned_data['Pitted'] = aligned_data['Pitted'].astype(int)
        
        # Ensure required columns exist
        required_columns = ['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall', 'Pitted']
        missing_columns = [col for col in required_columns if col not in aligned_data.columns]
        
        if missing_columns:
            print(f"Warning: Missing columns {missing_columns}, filling with default values")
            for col in missing_columns:
                if col == 'Pitted':
                    aligned_data[col] = 0
                elif col in ['TyreLife', 'FreshTyre', 'Rainfall']:
                    aligned_data[col] = 0
                elif col in ['AirTemp', 'TrackTemp']:
                    aligned_data[col] = 20.0  # Default temperature
                else:
                    aligned_data[col] = 0

        return aligned_data
        
    except Exception as e:
        raise Exception(f"Error preprocessing data: {str(e)}")


def train_and_save_model(data_df):
    """
    Trains a Random Forest Classifier and saves it to disk.
    
    Args:
        data_df (pd.DataFrame): Preprocessed training data
    
    Returns:
        tuple: (accuracy, data_size)
    """
    try:
        # Define features and target variable
        features = ['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
        target = 'Pitted'
        
        # Prepare data
        X = data_df[features].fillna(0)
        y = data_df[target].fillna(0)
        
        # Check if we have enough data
        if len(X) < 10:
            raise ValueError("Insufficient data for training. Need at least 10 samples.")
        
        # Split data (80/20)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Random Forest Classifier
        model = RandomForestClassifier(random_state=42, n_estimators=100)
        model.fit(X_train, y_train)
        
        # Calculate accuracy
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Save model
        joblib.dump(model, MODEL_PATH)
        
        print(f"Model trained and saved to {MODEL_PATH}")
        print(f"Training accuracy: {accuracy:.4f}")
        print(f"Dataset size: {len(data_df)} samples")
        
        return accuracy, len(data_df)
        
    except Exception as e:
        raise Exception(f"Error training model: {str(e)}")


def predict_pitstop(new_data):
    """
    Predicts pit stop recommendation using the trained model.
    
    Args:
        new_data (dict or list): Dictionary with feature values or list of values
    
    Returns:
        bool: True if pit stop recommended, False otherwise
    """
    try:
        # Check if model exists
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("No trained model found. Please train the model first.")
        
        # Load model
        model = joblib.load(MODEL_PATH)
        
        # Prepare input data
        if isinstance(new_data, dict):
            # Convert dict to DataFrame
            feature_order = ['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
            input_values = [new_data.get(feature, 0) for feature in feature_order]
            input_df = pd.DataFrame([input_values], columns=feature_order)
        else:
            # Assume it's a list/array
            feature_order = ['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
            if len(new_data) != len(feature_order):
                raise ValueError(f"Expected {len(feature_order)} features, got {len(new_data)}")
            input_df = pd.DataFrame([new_data], columns=feature_order)
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        return bool(prediction)
        
    except Exception as e:
        raise Exception(f"Error making prediction: {str(e)}")


# Main execution block for testing
if __name__ == '__main__':
    # Test the pipeline
    try:
        # Test data fetching and preprocessing
        test_years = [2021]
        test_gp = 'Baku'
        
        print("Testing data fetching and preprocessing...")
        data = fetch_and_preprocess_combined_data(test_gp, test_years)
        
        # Test model training
        print("Testing model training...")
        accuracy, data_size = train_and_save_model(data)
        
        # Test prediction
        print("Testing prediction...")
        test_input = {
            'LapNumber': 45,
            'TyreLife': 15,
            'FreshTyre': 1,
            'AirTemp': 22.5,
            'TrackTemp': 17.6,
            'Rainfall': 0
        }
        
        prediction = predict_pitstop(test_input)
        print(f"Prediction result: {prediction}")
        
    except Exception as e:
        print(f"Test failed: {str(e)}")

