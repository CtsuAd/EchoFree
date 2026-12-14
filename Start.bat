@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" serve.py start %*
) else if exist "%USERPROFILE%\AppData\Local\Python\bin\python.exe" (
  "%USERPROFILE%\AppData\Local\Python\bin\python.exe" serve.py start %*
) else (
  py -3 serve.py start %*
)
if errorlevel 1 pause
