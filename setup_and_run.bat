@echo off
REM GlucoTwin one-click setup and run for Windows.
REM Double-click this file, or in the VS Code terminal run:  .\setup_and_run.bat
REM Safe to run again: steps that are already done are skipped.
setlocal
cd /d "%~dp0"
title GlucoTwin
echo.
echo ================================================================
echo   GlucoTwin - research prototype, NOT a medical device
echo ================================================================

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto have_venv

echo [1/6] Creating a virtual environment in .venv ...
set "PYLAUNCH="
where py >nul 2>nul || goto try_python
py -3.12 -c "import sys" >nul 2>nul && (set "PYLAUNCH=py -3.12" & goto make_venv)
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul && (set "PYLAUNCH=py -3" & goto make_venv)
:try_python
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul && (set "PYLAUNCH=python" & goto make_venv)
echo.
echo ERROR: Python 3.11 or newer was not found.
echo Install Python 3.12 from https://www.python.org/downloads/ and tick
echo "Add python.exe to PATH" during installation, then run this file again.
pause
exit /b 1

:make_venv
echo       using: %PYLAUNCH%
%PYLAUNCH% -m venv .venv
if errorlevel 1 goto venv_failed

:have_venv
"%VENV_PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo ERROR: .venv uses a Python older than 3.11. Delete the .venv folder, install Python 3.12, and run again.
    pause
    exit /b 1
)

echo [2/6] Installing packages (first run takes a few minutes) ...
"%VENV_PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo       Full install failed; retrying without the optional SHAP package ...
    "%VENV_PY%" -m pip install --disable-pip-version-check -q -r requirements-core.txt
    if errorlevel 1 goto pip_failed
)

if exist "data\glucotwin.sqlite" (
    echo [3/6] Demo database found: data\glucotwin.sqlite
) else (
    echo [3/6] Building the synthetic demo database ...
    "%VENV_PY%" scripts\build_demo_db.py
    if errorlevel 1 goto step_failed
)

if exist "models\glucose_forecaster.joblib" (
    echo [4/6] Trained model found: models\glucose_forecaster.joblib
) else (
    echo [4/6] Training the forecasting model ...
    "%VENV_PY%" scripts\train_model.py
    if errorlevel 1 goto step_failed
)

echo [5/6] Terminal demo: replaying a held-out patient through the twin ...
echo.
"%VENV_PY%" scripts\demo_twin.py
if errorlevel 1 (
    echo       The saved model could not be used; retraining it ...
    "%VENV_PY%" scripts\train_model.py
    if errorlevel 1 goto step_failed
    "%VENV_PY%" scripts\demo_twin.py
)

echo.
echo [6/6] Starting the app. Your browser opens at http://localhost:8501
echo       Press Ctrl+C in this window to stop it.
"%VENV_PY%" -m streamlit run app\Home.py
exit /b 0

:venv_failed
echo ERROR: could not create the virtual environment.
pause
exit /b 1
:pip_failed
echo ERROR: package installation failed. Check your internet connection and try again.
pause
exit /b 1
:step_failed
echo ERROR: a setup step failed; see the message above.
pause
exit /b 1
