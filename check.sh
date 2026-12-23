#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for lab in 0*/*.py; do
    echo "Running $lab"
    python "$lab"
done
echo "All local runs completed."
