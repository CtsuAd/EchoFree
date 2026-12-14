@echo off
setlocal
cd /d "%~dp0"
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
if not exist ".venv\Scripts\python.exe" (
 echo Follow the Python setup in README.md first.
 exit /b 1
)
".venv\Scripts\python.exe" -u -m echofree.replay --full
set "RESULT=%ERRORLEVEL%"
if /i not "%~1"=="--no-pause" pause
exit /b %RESULT%
