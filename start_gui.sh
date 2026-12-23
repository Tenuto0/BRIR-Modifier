#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1

if [ -x .venv/bin/python ]; then
    PY=.venv/bin/python
elif [ -x skill/brir-modifier/.venv/bin/python ]; then
    PY=skill/brir-modifier/.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    echo "python3 was not found. Install Python 3.10 or newer and run this script again." >&2
    exit 1
fi

if "$PY" -c "import numpy, scipy, soundfile" >/dev/null 2>&1; then
    exec "$PY" -B brir_modifier_gui.py "$@"
fi

setup_failed() {
    echo "Setup failed. Check the messages above." >&2
    echo "If it keeps failing, delete the .venv folder and run this script again." >&2
    exit 1
}

if [ ! -x .venv/bin/python ]; then
    echo "Creating virtual environment in .venv ..."
    "$PY" -m venv .venv || setup_failed
fi
echo "Installing required packages ..."
.venv/bin/python -m pip install -r requirements.txt || setup_failed
exec .venv/bin/python -B brir_modifier_gui.py "$@"
