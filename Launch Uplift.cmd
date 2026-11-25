@echo off
rem Start the Uplift dashboard. On the first run, create a Python environment in
rem .venv next to this file and install the pinned packages. Later runs reinstall
rem only when requirements.txt or pyproject.toml has changed.
rem
rem Optional settings:
rem   UPLIFT_PYTHON       python.exe of an existing environment to use instead of .venv
rem   UPLIFT_BASE_PYTHON  Python 3.11 or 3.12 used to create .venv (default: py -3.11, py -3.12, python)
rem   UPLIFT_JAVA_HOME    Java 17 home for the optional H2O uplift forest
rem   UPLIFT_REGISTER_MLFLOW  0 to skip MLflow logging for simulations started from the app
setlocal
cd /d "%~dp0" || exit /b 1

if defined UPLIFT_PYTHON (
    set "PY=%UPLIFT_PYTHON%"
    goto run
)

set "VENV=%~dp0.venv"
set "PY=%VENV%\Scripts\python.exe"
if exist "%PY%" goto check_env

call :find_base_python || goto fail
echo Creating the Python environment in "%VENV%" ...
%BASE% -m venv "%VENV%" || goto fail

:check_env
"%PY%" -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo The environment in "%VENV%" does not start. Its base Python may have moved.
    echo Delete the .venv folder and run this launcher again to rebuild it.
    goto fail
)
fc /b requirements.txt "%VENV%\uplift-requirements.txt" >nul 2>&1 || goto install
fc /b pyproject.toml "%VENV%\uplift-pyproject.toml" >nul 2>&1 || goto install
goto run

:install
rem Keep pip's cache and build files off C:. Use the shared D: cache when it exists,
rem otherwise the project's work folder (ignored by Git).
if not defined PIP_CACHE_DIR if exist "D:\Tool\Users\imzha\AppData\Local\Cache" set "PIP_CACHE_DIR=D:\Tool\Users\imzha\AppData\Local\Cache\pip"
if not defined PIP_CACHE_DIR set "PIP_CACHE_DIR=%~dp0work\pip-cache"
if exist "D:\Tool\Users\imzha\AppData\Local\Temp" (
    set "TEMP=D:\Tool\Users\imzha\AppData\Local\Temp"
) else (
    if not exist "%~dp0work\tmp" mkdir "%~dp0work\tmp"
    set "TEMP=%~dp0work\tmp"
)
set "TMP=%TEMP%"
echo Installing packages into "%VENV%". The first run takes a few minutes ...
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto fail
"%PY%" -m pip install --disable-pip-version-check --no-deps -e . || goto fail
copy /y requirements.txt "%VENV%\uplift-requirements.txt" >nul
copy /y pyproject.toml "%VENV%\uplift-pyproject.toml" >nul

:run
rem H2O's uplift forest needs Java. Use a portable JRE under the shared D: tools folder when one exists.
if not defined UPLIFT_JAVA_HOME for /d %%J in ("D:\Tool\Users\imzha\Tools\temurin-jre17\jdk-*") do set "UPLIFT_JAVA_HOME=%%~fJ"
set "MLFLOW_DISABLE_AGENT_HINT=1"
"%PY%" -m streamlit run app/ui/streamlit_app.py --server.address 127.0.0.1 --server.headless false --browser.gatherUsageStats false
set "UPLIFT_EXIT=%ERRORLEVEL%"
if not "%UPLIFT_EXIT%"=="0" pause
exit /b %UPLIFT_EXIT%

:fail
echo Setup failed. See the messages above.
pause
exit /b 1

rem Set BASE to a Python 3.11 or 3.12 command. The project needs >=3.11,<3.13.
:find_base_python
set "CHECK=import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] < (3, 13) else 1)"
if defined UPLIFT_BASE_PYTHON (
    set BASE="%UPLIFT_BASE_PYTHON%"
    goto try_base
)
set "BASE=py -3.11"
%BASE% -c "%CHECK%" >nul 2>&1 && exit /b 0
set "BASE=py -3.12"
%BASE% -c "%CHECK%" >nul 2>&1 && exit /b 0
set "BASE=python"
:try_base
%BASE% -c "%CHECK%" >nul 2>&1 && exit /b 0
echo No Python 3.11 or 3.12 found. Install one, or set UPLIFT_BASE_PYTHON to its python.exe.
exit /b 1
