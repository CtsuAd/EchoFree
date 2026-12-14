@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" serve.py stop %*
) else if exist "%USERPROFILE%\AppData\Local\Python\bin\python.exe" (
  "%USERPROFILE%\AppData\Local\Python\bin\python.exe" serve.py stop %*
) else (
  py -3 serve.py stop %*
)
if errorlevel 1 pause
