"""Shared by the scripts: repo root, and the model cache default.

Import this before anything that imports huggingface_hub.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
