#!/usr/bin/env bash
# Install the reproduction environment from wheelhouse/ without the internet.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install --no-index --find-links wheelhouse -r requirements-reproduce.txt
python run_all.py --check
