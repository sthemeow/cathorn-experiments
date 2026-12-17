#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.11 .eval
uv pip install --python .eval/bin/python numpy==2.2.6 pillow==11.3.0
