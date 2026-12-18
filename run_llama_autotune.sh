#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 xzwx666
#
# Launch llama_autotune.py on Linux/macOS.
#
# GUI:
#   ./run_llama_autotune.sh
#
# CLI (headless):
#   ./run_llama_autotune.sh --cli --model /path/model.gguf \
#       --server /path/llama-server --ctx 262144

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    printf 'Error: Python 3 was not found. Install Python 3.9+ and try again.\n' >&2
    exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/llama_autotune.py" "$@"
