#!/usr/bin/env bash
set -euo pipefail

# Configuration
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PATH="$PROJECT_ROOT/.venv"
APP_PATH="$PROJECT_ROOT/rule-v1-demo/streamlit_app/app.py"

# Ensure venv exists
if [[ ! -x "$VENV_PATH/bin/python" ]]; then
  echo "Virtualenv not found at $VENV_PATH. Please create it and install pip packages first." >&2
  echo "For example:" >&2
  echo "  python3 -m venv $VENV_PATH && \"$VENV_PATH/bin/python\" -m pip install --upgrade pip" >&2
  exit 1
fi

# Prefer ffmpeg@6 (keg-only) for PyAV build compatibility
export PATH="/opt/homebrew/opt/ffmpeg@6/bin:$PATH"
export LDFLAGS="-L/opt/homebrew/opt/ffmpeg@6/lib"
export CPPFLAGS="-I/opt/homebrew/opt/ffmpeg@6/include"
export PKG_CONFIG_PATH="/opt/homebrew/opt/ffmpeg@6/lib/pkgconfig"

# Load environment variables from project .env if present (e.g., OPENAI_API_KEY)
if [[ -f "$PROJECT_ROOT/rule-v1-demo/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "$PROJECT_ROOT/rule-v1-demo/.env"
  set +a
fi

# Ensure the key is exported in this shell (venv won't clear env)
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# Echo a masked preview so we know it's loaded
if [[ -n "$OPENAI_API_KEY" ]]; then
  echo "OPENAI_API_KEY loaded: ${OPENAI_API_KEY:0:6}******"
else
  echo "WARNING: OPENAI_API_KEY is not set. VLM calls will be disabled."
fi

PY="$VENV_PATH/bin/python"
PIP="$VENV_PATH/bin/pip"

echo "Building av==12.0.0 against ffmpeg@6..."
"$PY" -m pip install --no-binary av av==12.0.0

echo "Installing project requirements..."
"$PY" -m pip install -r "$PROJECT_ROOT/rule-v1-demo/requirements.txt"

echo "Launching Streamlit app..."
exec "$VENV_PATH/bin/streamlit" run "$APP_PATH"


