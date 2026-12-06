#!/usr/bin/env bash
# Starts the API (port 8000) and the Streamlit UI (port 8501). Press Ctrl+C to stop both.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
trap 'kill 0' EXIT
python -m uvicorn app.main:app --port 8000 &
python -m streamlit run frontend/streamlit_app.py --server.port 8501
