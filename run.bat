@echo off
setlocal
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"
if exist ".venv\Scripts\python.exe" (
  set PY_EXE=.venv\Scripts\python.exe
) else (
  set PY_EXE=python
)
echo Starting EcoBin at http://127.0.0.1:8000 ...
"%PY_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
