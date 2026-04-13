# neuralNetworksProject

This project contains an emotion detection app using TensorFlow/Keras.

Environment (what I set up)
- Miniforge installed at `~/miniforge3`.
- Conda environment named `tf` with Python 3.11.
- TensorFlow packages installed: `tensorflow-macos` and `tensorflow-metal` (verified with TF 2.16.2).

Quick start
1. Open a new terminal (or source your `~/.zshrc`) so conda is initialized for zsh.

2. Option A — use the wrapper script (recommended):

```bash
# from the project root
./run_in_tf.sh
```

The wrapper activates the `tf` environment and runs `app.py`. It accepts optional extra arguments that will be forwarded to the Python command (for example, `./run_in_tf.sh emotion_classifier.py`).

2. Option B — activate manually and run:

```bash
# ensure miniforge is on PATH (if not already set by conda init)
export PATH="$HOME/miniforge3/bin:$PATH"
conda activate tf
python app.py
```

2. Option C — run directly without activating (uses conda to run a single command):

```bash
conda run -n tf python app.py
```

Notes & troubleshooting
- If you added new packages, run `conda run -n tf pip install <package>` or `conda activate tf` then `pip install <package>`.
- If you previously used system Python 3.13 and see TensorFlow import errors, make sure you run inside the `tf` env (Python 3.11) since TF wheels are not reliably provided for Python 3.13.
- To automatically enable `conda activate` in new shells, I ran `conda init zsh` which updates your `~/.zshrc`. Open a new terminal or run `source ~/.zshrc` to pick up changes.

If you'd like, I can add a `requirements.txt` or a small `dev` script to create the conda environment reproducibly.

### Pip-managed venv (optional)

If you prefer a standard pip-managed virtual environment (venv) instead of conda, I've created one that uses Python 3.11 (the one from the `tf` conda env) so TensorFlow works correctly.

From the project root you can:

```bash
# create a venv using the Python from the 'tf' conda env (already done):
# conda run -n tf python -m venv venv

# activate the venv (macOS / zsh)
source venv/bin/activate

# run the app
python app.py
```

The project contains a `requirements.txt` generated from that venv. To install into a fresh venv yourself:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Notes
- This venv was created with Python 3.11 (compatible with the TensorFlow macOS wheels). Using system Python 3.13 is likely to cause TensorFlow import/build issues.
- `requirements.txt` pins the packages I installed into the venv. If you need a minimal set (e.g., only Flask and TF), tell me and I can produce a slimmer `requirements.txt`.
