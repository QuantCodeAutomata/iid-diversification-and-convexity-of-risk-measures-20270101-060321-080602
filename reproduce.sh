#!/usr/bin/env bash
# Install the dependencies, run the tests and run every experiment.
set -euo pipefail
cd "$(dirname "$0")"

python -m pip install -r requirements.txt
python -m pytest
for i in 1 2 3 4 5 6 7; do
    python -m "exp.exp$i"
done
