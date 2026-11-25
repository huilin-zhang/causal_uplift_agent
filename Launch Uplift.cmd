@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not defined UPLIFT_PYTHON if exist ".venv\Scripts\python.exe" set "UPLIFT_PYTHON=.venv\Scripts\python.exe"
if not defined UPLIFT_PYTHON if exist "D:\Tool\Users\imzha\Envs\uplift-agent\Scripts\python.exe" set "UPLIFT_PYTHON=D:\Tool\Users\imzha\Envs\uplift-agent\Scripts\python.exe"
if not defined UPLIFT_PYTHON set "UPLIFT_PYTHON=python.exe"

"%UPLIFT_PYTHON%" -m streamlit run app/ui/streamlit_app.py --server.address 127.0.0.1 --server.headless false --browser.gatherUsageStats false
set "UPLIFT_EXIT=%ERRORLEVEL%"
if not "%UPLIFT_EXIT%"=="0" pause
exit /b %UPLIFT_EXIT%
