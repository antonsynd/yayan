"""Universal phone recognizers behind a small interface.

The default is ZIPA (Zhu et al., ACL 2025, https://github.com/lingjzhu/zipa),
a Zipformer CTC model trained on IPA Pack++, run from its ONNX export.  The
CR-CTC 500k checkpoints are CC BY 4.0.  Its inventory is single IPA characters
without tone marks, so tone cannot be evaluated with it.

Third-party imports are deferred so that importing this module stays cheap.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from .scoring import Normalization, phones


class PhoneRecognizer(Protocol):
    name: str

    def recognize(self, wav_path: str | os.PathLike) -> list[str]:
        """IPA phone tokens heard in an audio file."""
        ...

    def inventory(self) -> set[str]:
        """Every character the recognizer can emit (NFD)."""
        ...


ZIPA_MODELS = {
    "small": "anyspeech/zipa-small-crctc-500k",  # 64M params, 260 MB
    "large": "anyspeech/zipa-large-crctc-500k",  # 300M params, 1.2 GB
}
_SAMPLE_RATE = 16000


class ZipaRecognizer:
    """ZIPA CR-CTC with greedy decoding on onnxruntime (CPU)."""

    def __init__(
        self,
        size: str = "large",
        model_dir: str | os.PathLike | None = None,
    ):
        import onnxruntime as ort

        repo = ZIPA_MODELS[size]
        self.name = repo
        model_path, tokens_path = self._locate(repo, model_dir)
        self.tokens = {}
        for line in tokens_path.read_text(encoding="utf-8").splitlines():
            symbol, index = line.rsplit(maxsplit=1)
            self.tokens[int(index)] = symbol
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    @staticmethod
    def _locate(repo: str, model_dir) -> tuple[Path, Path]:
        """``model_dir``, else ``$HF_HOME/zipa/<name>``, else the HF Hub."""
        files = ("model.onnx", "tokens.txt")
        if model_dir is None and "HF_HOME" in os.environ:
            local = Path(os.environ["HF_HOME"]) / "zipa" / repo.split("/")[-1]
            if all((local / f).is_file() for f in files):
                model_dir = local
        if model_dir is not None:
            return tuple(Path(model_dir) / f for f in files)

        from huggingface_hub import hf_hub_download

        return tuple(Path(hf_hub_download(repo, f)) for f in files)

    def inventory(self) -> set[str]:
        import unicodedata

        chars = {
            c
            for symbol in self.tokens.values()
            if not symbol.startswith("<")
            for c in unicodedata.normalize("NFD", symbol)
        }
        # The vocabulary spells IPA ɡ as ASCII g; phones() maps it back.
        return chars | ({"ɡ"} if "g" in chars else set())

    def _features(self, wav_path):
        import kaldi_native_fbank as knf
        import numpy as np
        import soundfile as sf

        audio, rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if not len(audio):
            raise ValueError(f"no audio samples in {wav_path}")
        if rate != _SAMPLE_RATE:
            import soxr

            audio = soxr.resample(audio, rate, _SAMPLE_RATE)
        # The encoder fails on fewer than about 9 frames.
        audio = np.pad(audio, (0, max(0, _SAMPLE_RATE // 10 - len(audio))))

        # Matches lhotse's kaldi-compatible Fbank used to train ZIPA.
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = _SAMPLE_RATE
        opts.frame_opts.dither = 0.0
        opts.frame_opts.snip_edges = False
        opts.mel_opts.num_bins = 80
        opts.mel_opts.high_freq = -400
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(_SAMPLE_RATE, audio.tolist())
        fbank.input_finished()
        frames = [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
        return np.stack(frames).astype("float32")[None]

    def recognize(self, wav_path: str | os.PathLike) -> list[str]:
        import numpy as np

        features = self._features(wav_path)
        lengths = np.array([features.shape[1]], dtype=np.int64)
        log_probs, out_lengths = self.session.run(None, {"x": features, "x_lens": lengths})[:2]
        best = log_probs[0, : int(out_lengths[0])].argmax(axis=-1)
        symbols, previous = [], None
        for index in best.tolist():
            if index != previous and index != 0:  # 0 is the CTC blank
                symbol = self.tokens[index]
                if not symbol.startswith("<"):
                    symbols.append(symbol)
            previous = index
        return phones("".join(symbols), Normalization.none())


def load_recognizer(spec: str = "zipa-large", model_dir=None) -> PhoneRecognizer:
    """``zipa-small`` or ``zipa-large``."""
    family, _, size = spec.partition("-")
    if family == "zipa" and size in ZIPA_MODELS:
        return ZipaRecognizer(size, model_dir=model_dir)
    raise ValueError(f"unknown recognizer {spec!r}")
