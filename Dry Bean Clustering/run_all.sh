#!/usr/bin/env bash

# anchor all paths to the directory containing run_all.sh
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR" || exit 1
mkdir -p "$PROJECT_DIR/results"

# select the virtual environment python if present, otherwise use active python3
if [ -x "$PROJECT_DIR/../.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/../.venv/bin/python"
elif [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/.venv/bin/python"
else
    PYTHON="python3"
fi

run_step() {
    local step_num=$1
    local script_path="$PROJECT_DIR/scripts/step${step_num}.py"
    local log_path="$PROJECT_DIR/results/step${step_num}_output.txt"

    "$PYTHON" "$script_path" > "$log_path" 2>&1
    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "step ${step_num}: complete"
    else
        echo "step ${step_num}: ERROR (check results/step${step_num}_output.txt)"
        exit $exit_code
    fi
}

for step in 1 2 3 4; do
    run_step $step
done

echo "pipeline finished: Peters_DryBeanClusters.csv generated"

# run: bash "run_all.sh"