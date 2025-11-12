# pipeline.py

import fastf1
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
from datetime import timedelta
import os

def fetch_race_data(year, gp_name):
    """
    Step 1: Fetches and loads raw lap, telemetry, and weather data for a specified race.
    """
    # Check if the cache directory exists, and create it if it doesn't
    cache_dir = 'cache'
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
        print(f"Created cache directory: {cache_dir}")

    fastf1.Cache.enable_cache(cache_dir)
    session = fastf1.get_session(year, gp_name, 'R')
    session.load()
    laps_data = session.laps
    telemetry_data = session.car_data
    weather_data = session.weather_data

    return laps_data, telemetry_data, weather_data


def preprocess_data(laps, telemetry, weather):
    """
    Step 2: Cleans and preprocesses the race data, merging it into a single dataframe
    for modeling.
    """
    # Preprocess Laps Data
    laps['PitIn'] = laps['LapStartTime'] + pd.to_timedelta(laps['PitInTime'], unit='s')
    laps['PitOut'] = laps['LapStartTime'] + pd.to_timedelta(laps['PitOutTime'], unit='s')
    laps['Pitted'] = laps['PitInTime'].notna()
    laps['TyreLife'].fillna(0, inplace=True)
    laps['FreshTyre'].fillna(False, inplace=True)
    laps.dropna(subset=['LapTime'], inplace=True)

    # Preprocess Weather Data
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

    # Removing columns we do not need for further analysis
    drop_cols = ['DeletedReason']
    aligned_data = cleaned_data.drop(columns=drop_cols)

    # Convert boolean columns to integer for model training
    aligned_data['FreshTyre'] = aligned_data['FreshTyre'].astype(int)
    aligned_data['Pitted'] = aligned_data['Pitted'].astype(int)

    return aligned_data


def train_pitstop_model(data_df):
    """
    Step 3: Trains a Random Forest Classifier model on the preprocessed data
    and returns the trained model, while also printing its accuracy.
    """
    # Define features and target variable
    features = ['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']
    target = 'Pitted'

    X = data_df[features].fillna(0)  # Fill NaN values for training
    y = data_df[target].fillna(0)

    # Split data and train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Make predictions and calculate accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy:.4f}")

    return model


def predict_pitstop(model, new_data):
    """
    Step 4: Uses the trained model to predict whether a pit stop will occur
    given a new set of data points.

    Parameters:
    model: The trained Random Forest Classifier.
    new_data: A pandas DataFrame with a single row of new data. It must have the same
              feature columns as the training data.
    """
    prediction = model.predict(new_data)

    return prediction[0]  # Return the single boolean prediction


# Main execution block to demonstrate the pipeline
if __name__ == '__main__':
    # Define race parameters
    YEAR = 2021
    GP_NAME = 'Baku'

    # Step 1: Fetch data
    print(f"Fetching data for {YEAR} {GP_NAME}...")
    laps, telemetry, weather = fetch_race_data(YEAR, GP_NAME)

    # Step 2: Preprocess data
    print("Preprocessing data...")
    preprocessed_df = preprocess_data(laps, telemetry, weather)

    # Step 3: Train model and print accuracy
    print("Training the model...")
    trained_model = train_pitstop_model(preprocessed_df)

    # Step 4: Make a hypothetical prediction
    # Example scenario: a new situation for the model to predict
    # This example is based on the features used for training
    new_situation_data = pd.DataFrame([[45, 15, 1, 22.5, 17.6, 0]],
                                      columns=['LapNumber', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp',
                                               'Rainfall'])

    print("\nMaking a prediction for a hypothetical situation...")
    prediction = predict_pitstop(trained_model, new_situation_data)

    if prediction:
        print("Prediction: The model suggests a pit stop is likely.")
    else:
        print("Prediction: The model suggests a pit stop is NOT likely.")