Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Starting UrbanGen AI Platform..." -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan

Set-Location -Path $PSScriptRoot
python -m streamlit run app.py --server.port 8501
