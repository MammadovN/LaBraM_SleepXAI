"""Shared helpers for the command-line scripts (makes the package importable without installation)."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def get_device(name="cuda"):
    import torch
    return torch.device(name if (name != "cuda" or torch.cuda.is_available()) else "cpu")


def save_json(obj, path):
    def default(o):
        if hasattr(o, "tolist"):  # numpy arrays and scalars, torch tensors
            return o.tolist()
        return str(o)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def write_text(text, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"--> saved {path}")


def read_test_result(run):
    """Test evaluation written by 03_evaluate_test.py into <run>/test/; fails loudly when it is missing."""
    path = Path(run) / "test" / "test_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/03_evaluate_test.py on {run} first")
    return json.loads(path.read_text(encoding="utf-8"))


def read_run_config(run):
    """config.json written by 02_finetune.py (seed, split, architecture, training arguments)."""
    return json.loads((Path(run) / "config.json").read_text(encoding="utf-8"))


CODE_PATHS =("labram_sleep", "scripts", "configs", "experiments", "tests", "requirements.txt")


def git_info():
    """Commit of the code that produced a result, and whether the code (not result files) had uncommitted changes."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
