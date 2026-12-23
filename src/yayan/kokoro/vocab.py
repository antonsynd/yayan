"""Kokoro's symbol vocabulary, read from the model's ``config.json``."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_REPO_ID = "hexgrad/Kokoro-82M"


def load_vocab(
    config_path: str | Path | None = None, repo_id: str = DEFAULT_REPO_ID
) -> dict[str, int]:
    """Return ``{symbol: input id}``.

    Without ``config_path``, fetches ``config.json`` (not the weights) from the
    Hugging Face cache or hub.
    """
    if config_path is None:
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(repo_id=repo_id, filename="config.json")
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)["vocab"]
