@echo off
title UrbanGen AI - Streamlit GUI
echo ============================================================
echo   Starting UrbanGen AI Platform...
echo ============================================================
cd /d "%~dp0"
python -m streamlit run app.py --server.port 8501
pause
