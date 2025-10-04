import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import fastf1
import warnings

# Suppress the FutureWarning from pandas
warnings.filterwarnings('ignore', category=FutureWarning)

# Ensure cache directory exists
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)


def fetch_race_data(year, gp_name):
    """
    Fetches and loads raw lap and weather data for a specified race.
    """
    try:
        session = fastf1.get_session(year, gp_name, 'R')
        session.load()

        laps_data = session.laps
        weather_data = session.weather_data

        print(f"✅ Successfully fetched data for {year} {gp_name}.")
        return laps_data, weather_data
    except Exception as e:
        print(f"❌ Could not fetch data for {year} {gp_name}: {e}")
        return None, None


def preprocess_for_tire_compound_prediction(laps, weather, year):
    """
    Prepares a dataset for predicting the tire compound to use during a pit stop.
    """
    laps_copy = laps.copy()
    weather_copy = weather.copy()

    laps_copy['Pitted'] = laps_copy['PitInTime'].notna()
    laps_copy.dropna(subset=['LapTime'], inplace=True)
    laps_copy['TyreLife'] = laps_copy['TyreLife'].fillna(0)
    laps_copy['FreshTyre'] = laps_copy['FreshTyre'].astype(int)

    weather_copy['Time'] = pd.to_timedelta(weather_copy['Time'])
    weather_copy['Rainfall'] = weather_copy['Rainfall'].fillna(False).astype(int)
    weather_copy['TrackTemp'] = weather_copy['TrackTemp'].ffill()

    aligned_data = pd.merge_asof(
        laps_copy.sort_values('Time'),
        weather_copy.sort_values('Time'),
        on='Time',
        direction='nearest'
    )

    pit_stops_laps = aligned_data[aligned_data['Pitted'] == 1].copy()

    new_compounds = []
    for index in pit_stops_laps.index:
        try:
            new_compounds.append(aligned_data.loc[index + 1, 'Compound'])
        except KeyError:
            new_compounds.append(None)

    pit_stops_laps['NewCompound'] = new_compounds

    features_and_target = pit_stops_laps[[
        'LapNumber', 'Driver', 'Position', 'TyreLife', 'FreshTyre',
        'AirTemp', 'TrackTemp', 'Rainfall', 'NewCompound'
    ]].dropna()

    features_and_target['Year'] = year
    return features_and_target


# Main execution block
if __name__ == '__main__':
    # Step 1: Fetch and combine data for the last 10 years of the British Grand Prix (Silverstone)
    print("--- Data Gathering ---")
    years = range(2020, 2024)
    gp_names = ['Silverstone', 'British Grand Prix']
    all_races_data = []

    for year in years:
        laps_data = None
        weather_data = None

        for gp_name in gp_names:
            try:
                laps_data, weather_data = fetch_race_data(year, gp_name)
                if laps_data is not None and not laps_data.empty:
                    break
            except Exception:
                continue

        if laps_data is not None and not laps_data.empty:
            preprocessed_df = preprocess_for_tire_compound_prediction(laps_data, weather_data, year)
            all_races_data.append(preprocessed_df)

    if not all_races_data:
        print("\nNo data could be fetched to create a combined dataset.")
    else:
        combined_data = pd.concat(all_races_data, ignore_index=True)
        print(f"\nTotal number of rows in the combined dataset: {len(combined_data)}")
        print("Final DataFrame Info:")
        combined_data.info()

        # Step 2: Prepare data for the model
        print("\n--- Model Training & Evaluation ---")
        X = combined_data[['LapNumber', 'Position', 'TyreLife', 'FreshTyre', 'AirTemp', 'TrackTemp', 'Rainfall']]
        y = combined_data['NewCompound']

        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        encoded_labels = le.classes_

        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

        # Step 3: Perform Hyperparameter Tuning for XGBoost
        print("\nStarting hyperparameter tuning with GridSearchCV...")
        xgb_model = XGBClassifier(objective='multi:softmax', eval_metric='mlogloss', use_label_encoder=False,
                                  random_state=42)

        param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }

        grid_search = GridSearchCV(estimator=xgb_model, param_grid=param_grid, cv=5,
                                   scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        best_params = grid_search.best_params_
        best_model = grid_search.best_estimator_

        # Step 4: Evaluate the Best Model on the Test Set
        print("\n--- Hyperparameter Tuning Results ---")
        print(f"Best Parameters: {best_params}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

        print("\n--- Final Model Performance on Test Set ---")
        y_pred = best_model.predict(X_test)
        y_pred_decoded = le.inverse_transform(y_pred)
        y_test_decoded = le.inverse_transform(y_test)

        print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test_decoded, y_pred_decoded))

        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test_decoded, y_pred_decoded, labels=le.classes_)
        cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
        print(cm_df)
