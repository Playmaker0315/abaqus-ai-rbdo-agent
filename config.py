"""Project configuration for CAE-AI Bracket Optimization."""

from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent
ABAQUS_SCRIPTS_DIR = PROJECT_ROOT / "abaqus_scripts"
RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"

# Preferred Abaqus 2026 Learning Edition launcher on this machine
DEFAULT_ABAQUS_CANDIDATES = [
    Path(r"D:\04_tool\CAE\2026LE\win_b64\code\bin\SMALauncherLE.exe"),
    Path(r"D:\04_tool\Commands\abaqus.bat"),
]


def get_abaqus_executable() -> str:
    """Return a working Abaqus executable path."""
    for candidate in DEFAULT_ABAQUS_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    found = shutil.which("abaqus")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate Abaqus executable. Please update DEFAULT_ABAQUS_CANDIDATES in config.py."
    )
