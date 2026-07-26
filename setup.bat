@echo off
setlocal
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 goto :error
echo.
echo Setup completed successfully.
pause
exit /b 0
:error
echo.
echo Setup failed. Read the error above.
pause
exit /b 1
