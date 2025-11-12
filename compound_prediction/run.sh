#!/bin/bash

# F1 Tire Compound Prediction API - Run Script

echo "🏁 F1 Tire Compound Prediction API"
echo "==================================="

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "✅ Docker and Docker Compose are available"

# Create necessary directories
mkdir -p cache models

echo "📁 Created cache and models directories"

# Build and run with Docker Compose
echo "🐳 Building and starting the application..."
docker-compose up --build -d

# Wait for the application to start
echo "⏳ Waiting for the application to start..."
sleep 10

# Check if the application is running
echo "🔍 Checking application health..."
if curl -f http://localhost:5001/health > /dev/null 2>&1; then
    echo "✅ Application is running successfully!"
    echo "🌐 API is available at: http://localhost:5001"
    echo ""
    echo "Available endpoints:"
    echo "  POST /train - Train model with GP and years data"
    echo "  POST /predict - Get tire compound prediction"
    echo "  GET /health - Health check"
    echo "  GET /model-status - Check if model exists"
    echo ""
    echo "📚 See README.md for detailed usage examples"
else
    echo "❌ Application failed to start. Check the logs:"
    docker-compose logs
    exit 1
fi
