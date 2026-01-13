#!/bin/bash
# KAN for PK/PD Benchmark - Frontend Launcher
# Launches the Streamlit web interface

set -e  # Exit on any error

echo "=========================================="
echo "KAN for PK/PD Benchmark - Frontend"
echo "=========================================="

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "Streamlit not found. Installing..."
    pip install streamlit plotly
fi

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd):$(pwd)/src"

echo "Starting Streamlit frontend..."
echo "=========================================="
echo "Access the application at: http://localhost:8501"
echo "=========================================="

# Run the Streamlit app
streamlit run src/frontend/app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false