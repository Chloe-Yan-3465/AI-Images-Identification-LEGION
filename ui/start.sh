#!/usr/bin/env bash
set -euo pipefail

UI_ROOT="/root/autodl-tmp/LEGION/ui"
VENV_ROOT="/root/autodl-tmp/venvs/legion-ui"
ENV_FILE="$UI_ROOT/.env"
LOG_DIR="/root/autodl-tmp/logs"

if [[ ! -x "$VENV_ROOT/bin/uvicorn" ]]; then
  echo "UI venv 不存在：$VENV_ROOT" >&2
  exit 1
fi
if [[ ! -f "$ENV_FILE" ]]; then
  echo "环境文件不存在：$ENV_FILE" >&2
  exit 1
fi

set -a
source "$ENV_FILE"
set +a

mkdir -p "$LOG_DIR"
cd "$UI_ROOT"
exec "$VENV_ROOT/bin/uvicorn" app:app \
  --host 0.0.0.0 \
  --port "${LEGION_UI_PORT:-8000}" \
  --workers 1
