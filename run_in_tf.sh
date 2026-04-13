#!/usr/bin/env zsh
# Wrapper to run this project inside the 'tf' conda environment (Miniforge)
# Usage: ./run_in_tf.sh [script-to-run.py] [args...]

# Ensure Miniforge is on PATH for this script
export PATH="$HOME/miniforge3/bin:$PATH"

# Source conda.sh so `conda` and `conda activate` are available in non-login shells
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi

# Activate the environment
conda activate tf || {
  echo "Failed to activate conda env 'tf'. Make sure it exists (conda create -n tf python=3.11)."
  exit 1
}

# Determine script to run (default: app.py)
SCRIPT=${1:-app.py}
shift 1 || true

python "$SCRIPT" "$@"
