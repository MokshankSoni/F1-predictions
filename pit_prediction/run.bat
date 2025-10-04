@echo off
REM F1 Pit Stop Prediction API - Run Script for Windows

echo 🏁 F1 Pit Stop Prediction API
echo ==============================

REM Check if Docker is installed
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Docker is not installed. Please install Docker first.
    pause
    exit /b 1
)

REM Check if Docker Compose is installed
docker-compose --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Docker Compose is not installed. Please install Docker Compose first.
    pause
    exit /b 1
)

echo ✅ Docker and Docker Compose are available

REM Create necessary directories
if not exist cache mkdir cache
if not exist models mkdir models

echo 📁 Created cache and models directories

REM Build and run with Docker Compose
echo 🐳 Building and starting the application...
docker-compose up --build -d

REM Wait for the application to start
echo ⏳ Waiting for the application to start...
timeout /t 10 /nobreak >nul

REM Check if the application is running
echo 🔍 Checking application health...
curl -f http://localhost:5000/health >nul 2>&1
if %errorlevel% equ 0 (
    echo ✅ Application is running successfully!
    echo 🌐 API is available at: http://localhost:5000
    echo.
    echo Available endpoints:
    echo   POST /train - Train model with GP and years data
    echo   POST /predict - Get pit stop prediction
    echo   GET /health - Health check
    echo   GET /model-status - Check if model exists
    echo.
    echo 📚 See README.md for detailed usage examples
    echo 🧪 Run 'python test_api.py' to test the API
    echo 📖 Run 'python example_usage.py' to see usage examples
) else (
    echo ❌ Application failed to start. Check the logs:
    docker-compose logs
    pause
    exit /b 1
)

pause

