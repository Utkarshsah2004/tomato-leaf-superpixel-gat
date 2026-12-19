import os
import random
from pathlib import Path
import numpy as np
import torch


DEFAULT_RELATIVE_DATA_DIR = Path("data") / "Tomato Leaf Disease"


def get_data_dir(custom_dir=None) -> Path:
    """Resolve dataset root directory portably without machine-specific paths.

    Resolution priority:
      1. Explicit `custom_dir` argument (e.g., `--data-dir` CLI flag)
      2. `TOMATO_DATA_DIR` environment variable
      3. `./data/Tomato Leaf Disease` relative to the repository root
    """
    if custom_dir:
        return Path(custom_dir).expanduser().resolve()
    env_dir = os.environ.get("TOMATO_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    repo_root = Path(__file__).resolve().parent.parent
    return (repo_root / DEFAULT_RELATIVE_DATA_DIR).resolve()


def setup_environment(seed: int = 42, deterministic: bool = True) -> torch.device:
    """Configure random seeds and optional strict CUDA/cuDNN determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
