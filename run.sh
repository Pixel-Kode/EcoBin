#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -x ".venv/bin/python" ]; then
  PY_EXE=".venv/bin/python"
elif [ -x ".venv/Scripts/python.exe" ]; then
  PY_EXE=".venv/Scripts/python.exe"
else
  PY_EXE="python"
fi
echo "Starting EcoBin at http://127.0.0.1:8000 ..."
exec "$PY_EXE" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
