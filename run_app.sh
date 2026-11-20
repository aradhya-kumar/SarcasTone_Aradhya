#!/bin/bash
# ==============================================================================
# SarcasTone: 1-Click Streamlit Application Launcher
# ==============================================================================

# Change directory to the script's folder
cd "$(dirname "$0")"

echo "=========================================================="
echo "🎭 Starting SarcasTone Interactive Web Demonstration..."
echo "=========================================================="

# Check for virtualenv, homebrew, or system streamlit
if [ -f "./sarcastone_env/bin/streamlit" ]; then
    STREAMLIT_BIN="./sarcastone_env/bin/streamlit"
elif [ -f "/opt/homebrew/bin/streamlit" ]; then
    STREAMLIT_BIN="/opt/homebrew/bin/streamlit"
elif command -v streamlit &> /dev/null; then
    STREAMLIT_BIN="streamlit"
else
    echo "❌ Error: Streamlit was not found in standard paths."
    echo "Please run: pip install streamlit"
    exit 1
fi

# Set temporary matplotlib cache to avoid Mac permission warnings
export MPLCONFIGDIR="/tmp/matplotlib"

echo "Using Streamlit at: $STREAMLIT_BIN"
echo "Opening browser at: http://localhost:8501"
echo "Press Ctrl+C in this terminal window to stop the application."
echo "=========================================================="

# Launch the app
"$STREAMLIT_BIN" run app.py

