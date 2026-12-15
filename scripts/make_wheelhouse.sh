#!/usr/bin/env bash
# Download every package of requirements-reproduce.txt into wheelhouse/ (run ONCE, while online).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip download -r requirements-reproduce.txt -d wheelhouse --only-binary=:all:
echo "Wheelhouse ready in $(pwd)/wheelhouse"
