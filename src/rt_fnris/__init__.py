"""
Command-line entry point for the uv project (`uv run rt-fnris`).

The toolbox itself lives at the project root (main.py, core/, ui/,
config.py), not inside this package; this package only gives uv a script
to install. main() puts the project root on sys.path, makes it the working
directory (the app reads and writes relative paths such as data/ and
decoders/, exactly as with `uv run main.py` from the root) and starts the
app. It relies on uv's default editable install of the project, which keeps
this file inside the source tree.
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/rt_fnris/__init__.py -> project root


def main() -> None:
    """Starts the fNIRS toolbox (the root main.py's main()) from the project root."""
    if not (PROJECT_ROOT / "main.py").is_file():
        raise SystemExit(
            f"rt-fnris: main.py not found in {PROJECT_ROOT}. The command works with uv's editable "
            "install (`uv sync` in the project folder); otherwise run `python main.py` there.")
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))
    from main import main as run_app
    run_app()
