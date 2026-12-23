"""Synthesis from a raw Kokoro phoneme string, using ``KModel`` directly."""

from __future__ import annotations

from .vocab import DEFAULT_REPO_ID

SAMPLE_RATE = 24_000
DEFAULT_VOICE = "zf_xiaobei"  # a Mandarin voice
# One unit of the model's predicted duration. KModel stretches its features by
# these durations and the decoder emits 600 samples per frame, so the audio is
# exactly sum(durations) * 600 samples long.
SAMPLES_PER_FRAME = 600
# Sounds come out about 3 frames (75 ms) before their predicted slot: measured
# on sibilant edges and voicing onsets, and Kokoro's own
# KPipeline.join_timestamps subtracts the same 3 frames.
LEAD_FRAMES = 3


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
        return self.model(phonemes, self._style(phonemes, voice), speed).numpy()

    def synthesize_with_spans(self, phonemes: str, voice: str, speed: float = 1.0):
        """Like :meth:`synthesize`, but return ``(audio, spans)``.

        ``spans`` holds one ``(start_s, end_s)`` per character of ``phonemes``,
        taken from the durations the model itself predicted and rendered with,
        moved `LEAD_FRAMES` earlier. Expect errors of a frame or two (25-50 ms).
        Leading and trailing silence belong to no symbol.
        """
        output = self.model(phonemes, self._style(phonemes, voice), speed, return_output=True)
        audio = output.audio.numpy()
        durations = output.pred_dur.tolist()  # begin marker, one per symbol, end marker
        if len(durations) != len(phonemes) + 2 or sum(durations) * SAMPLES_PER_FRAME != len(audio):
            raise RuntimeError("Kokoro's durations do not match its audio; spans would be wrong")
        edges = [durations[0] - LEAD_FRAMES]
        for duration in durations[1:-1]:
            edges.append(edges[-1] + duration)
        times = [max(0, edge) * SAMPLES_PER_FRAME / SAMPLE_RATE for edge in edges]
        return audio, list(zip(times, times[1:]))

    def _style(self, phonemes: str, voice: str):
        """Check the phoneme string and return the voice's style vector for it."""
        unknown = sorted({c for c in phonemes if c not in self.vocab})
        if unknown:
            raise ValueError(f"symbols not in Kokoro vocab: {unknown}")
        limit = self.model.context_length - 2
        if not 0 < len(phonemes) <= limit:
            raise ValueError(f"need 1..{limit} phonemes, got {len(phonemes)}")
        # The voice file holds one style vector per phoneme-string length.
        return self._voice(voice)[len(phonemes) - 1]
