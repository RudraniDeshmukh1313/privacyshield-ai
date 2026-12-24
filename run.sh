#!/usr/bin/env bash
# PrivacyShield AI - Quick Launch Script
# Automatically activates the isolated virtual environment and launches Streamlit.

set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [ -f "venv/bin/activate" ]; then
    echo "🛡️ Activating PrivacyShield AI virtual environment..."
    source venv/bin/activate
else
    echo "❌ Error: Virtual environment 'venv' not found in $PROJECT_DIR"
    exit 1
fi

echo "🚀 Starting PrivacyShield AI Streamlit Dashboard..."
python -m streamlit run app.py
