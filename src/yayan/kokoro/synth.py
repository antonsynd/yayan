"""Synthesis from a raw Kokoro phoneme string, using ``KModel`` directly."""

from __future__ import annotations

from .vocab import DEFAULT_REPO_ID

SAMPLE_RATE = 24_000
DEFAULT_VOICE = "zf_xiaobei"  # a Mandarin voice


class KokoroSynthesizer:
    """Stock Kokoro-82M without ``KPipeline``, so no G2P is involved."""

    def __init__(self, repo_id: str = DEFAULT_REPO_ID, device: str = "cpu"):
        from kokoro.model import KModel

        self.repo_id = repo_id
        self.device = device
        self.model = KModel(repo_id=repo_id).to(device).eval()
        self.vocab: dict[str, int] = self.model.vocab
        self._voices: dict = {}

    def _voice(self, voice: str):
        if voice not in self._voices:
            import torch
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(self.repo_id, f"voices/{voice}.pt")
            self._voices[voice] = torch.load(path, weights_only=True)
        return self._voices[voice]

    def synthesize(self, phonemes: str, voice: str, speed: float = 1.0):
        """Return mono float32 audio at ``SAMPLE_RATE``.

        Raises:
            ValueError: on an empty or over-long string, or on any symbol outside
                the vocabulary (``KModel`` would otherwise skip it silently).
        """
        unknown = sorted({c for c in phonemes if c not in self.vocab})
        if unknown:
            raise ValueError(f"symbols not in Kokoro vocab: {unknown}")
        limit = self.model.context_length - 2
        if not 0 < len(phonemes) <= limit:
            raise ValueError(f"need 1..{limit} phonemes, got {len(phonemes)}")
        # The voice file holds one style vector per phoneme-string length.
        ref_s = self._voice(voice)[len(phonemes) - 1]
        return self.model(phonemes, ref_s, speed).numpy()
