# F1 Tire Compound Prediction API

A Flask-based API for predicting F1 tire compound strategies using XGBoost machine learning. The system uses historical race data from FastF1 to train an XGBoost Classifier that can recommend tire compounds based on current race conditions.

## Features

- **On-Demand Training**: Train models with specific Grand Prix and year ranges
- **Real-time Predictions**: Get tire compound recommendations based on current race conditions
- **Docker Support**: Fully containerized application
- **Comprehensive Error Handling**: Robust error handling with detailed error messages
- **Data Caching**: Automatic caching of FastF1 data for improved performance

## API Endpoints

### POST /train

Train a new model with specified Grand Prix and years.

**Request Body:**

```json
{
  "gp": "Silverstone",
  "years": [2020, 2021, 2022, 2023]
}
```

**Response:**

```json
{
  "status": "success",
  "accuracy": 0.8542,
  "data_size": 245,
  "gp": "Silverstone",
  "years": [2020, 2021, 2022, 2023]
}
```

### POST /predict

Get tire compound recommendation based on current race conditions.

**Request Body:**

```json
{
  "LapNumber": 30,
  "Position": 5,
  "TyreLife": 15,
  "FreshTyre": 0,
  "AirTemp": 22.5,
  "TrackTemp": 35.0,
  "Rainfall": 0
}
```

**Response:**

```json
{
  "status": "success",
  "predicted_compound": "SOFT",
  "input_features": {
    "LapNumber": 30,
    "Position": 5,
    "TyreLife": 15,
    "FreshTyre": 0,
    "AirTemp": 22.5,
    "TrackTemp": 35.0,
    "Rainfall": 0
  }
}
```

### GET /health

Health check endpoint.

**Response:**

```json
{
  "status": "healthy",
  "message": "F1 Tire Compound Prediction API is running"
}
```

### GET /model-status

Check if a trained model exists.

**Response:**

```json
{
  "model_exists": true,
  "encoder_exists": true,
  "model_path": "xgb_model.joblib",
  "encoder_path": "label_encoder.joblib"
}
```

## Model Details

- **Algorithm**: XGBoost Classifier (Multiclass Classification)
- **Target Variable**: NewCompound (encoded using LabelEncoder)
- **Hyperparameters**:
  - `n_estimators`: 100
  - `learning_rate`: 0.1
  - `max_depth`: 5
  - `objective`: multi:softmax
- **Features**:
  - `LapNumber`: Current lap number
  - `Position`: Current position in race
  - `TyreLife`: Number of laps on current tyres
  - `FreshTyre`: Whether tyres are fresh (1) or used (0)
  - `AirTemp`: Air temperature in Celsius
  - `TrackTemp`: Track temperature in Celsius
  - `Rainfall`: Whether it's raining (1) or not (0)

## Installation and Usage

### Using Docker (Recommended)

1. **Build the Docker image:**

```bash
docker build -t f1-compound-prediction .
```

2. **Run the container:**

```bash
docker run -p 5001:5000 f1-compound-prediction
```

### Using Docker Compose

1. **Run with docker-compose:**

```bash
docker-compose up --build
```

The API will be available at `http://localhost:5001`

### Local Development

1. **Install dependencies:**

```bash
pip install -r requirements.txt
```

2. **Run the application:**

```bash
python app.py
```

The API will be available at `http://localhost:5000`

## Usage Examples

### Training a Model

```bash
curl -X POST http://localhost:5001/train \
  -H "Content-Type: application/json" \
  -d '{
    "gp": "Silverstone",
    "years": [2020, 2021, 2022, 2023]
  }'
```

### Getting a Prediction

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LapNumber": 30,
    "Position": 5,
    "TyreLife": 15,
    "FreshTyre": 0,
    "AirTemp": 22.5,
    "TrackTemp": 35.0,
    "Rainfall": 0
  }'
```

## Available Grand Prix Names

Some common Grand Prix names for the `gp` parameter:

- "Silverstone"
- "British Grand Prix"
- "Baku"
- "Monaco"
- "Spa"
- "Monza"
- "Suzuka"
- "Interlagos"
- "Abu Dhabi"

## Error Handling

The API includes comprehensive error handling for:

- Invalid Grand Prix names
- Invalid year ranges
- Missing or invalid feature values
- Data fetching failures
- Model training failures
- Missing trained models

All errors return JSON responses with detailed error messages and appropriate HTTP status codes.

## Data Caching

The application automatically caches FastF1 data in the `cache` directory to improve performance on subsequent requests. The cache persists between container restarts.

## Model Persistence

- Models are saved as `xgb_model.joblib` in the application directory
- Label encoders are saved as `label_encoder.joblib`
- Each training request overwrites the previous model
- Models persist between container restarts

## Development

### Running Tests

```bash
python training_pipeline.py
```

This will run a basic test of the data pipeline with sample data.

### Project Structure

```
compound_prediction/
├── app.py                 # Flask API application
├── training_pipeline.py   # Core ML pipeline functions
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker configuration
├── docker-compose.yml    # Docker Compose configuration
├── README.md             # This file
└── cache/                # FastF1 data cache (created automatically)
```

## License

This project is for educational and research purposes.
