#!/bin/bash
# Create the project virtual environment and install all dependencies.
# Run once from the repository root:  bash scripts/setup_env.sh
set -e
cd "$(dirname "$0")/.."

python3 -m venv env
source env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo
echo "Environment ready. Activate it with:  source env/bin/activate"
