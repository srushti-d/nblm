@echo off
cd /d "%~dp0"

rem Stop Streamlit asking for an email on first run
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" 2>nul
  (echo [general]& echo email = "") > "%USERPROFILE%\.streamlit\credentials.toml"
)

call venv\Scripts\activate
streamlit run app.py --browser.gatherUsageStats false
pause
