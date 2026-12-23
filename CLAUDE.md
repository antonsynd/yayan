# CLAUDE.md

yayan (雅言): TTS for reconstructed Middle Chinese. Characters → IPA (deterministic, from rhyme-book data) → Kokoro-82M from raw phonemes → phone-error-rate evaluation. See README.md for status and layout.

## Commands

```bash
.venv/bin/python -m pytest                                   # all tests; no model downloads
.venv/bin/python scripts/hanzi_to_ipa.py 白日依山盡
.venv/bin/python scripts/speak.py --dry-run 白日依山盡        # no torch needed
.venv/bin/python scripts/speak.py 白日依山盡                  # needs torch
.venv/bin/python scripts/eval_per.py output/speak/manifest.json
```

Install into the existing venv with `uv pip install --python .venv/bin/python ...`. Do not run `uv sync`; there is no lockfile and it would strip the extras.

## Running inside the Claude Code sandbox

- `import torch` aborts in the sandbox (JIT memory protection). Anything that synthesizes audio must run with the sandbox disabled. Tests, the front end, `--dry-run` and `eval_per.py` (ONNX) run fine inside it.
- `~/.cache` is not writable: use `UV_CACHE_DIR=$PWD/.uv-cache` and `HF_HOME=$PWD/.hf-cache` (both gitignored). Scripts default `HF_HOME` to `.hf-cache`.
- uv needs `SSL_CERT_FILE=/etc/ssl/cert.pem`. Hugging Face downloads need `HF_HUB_DISABLE_XET=1`; with models already cached, set `HF_HUB_OFFLINE=1`.
- The ZIPA recognizer files were fetched by hand into `.hf-cache/zipa/<name>/`; the normal Hub download path is unverified.
- espeak-ng is not installed and nothing here needs it.

## Conventions

- Tone categories (平上去入) are data. Pitch contours are conjecture and live only in `src/yayan/frontend/tones.py`.
- Nothing is dropped silently. IPA that Kokoro cannot express is either listed in `STOCK_SUBSTITUTIONS` (`src/yayan/kokoro/middle_chinese.py`) or reported as unsupported. Kokoro's own model skips unknown characters without warning, so `KokoroSynthesizer.synthesize` raises on them.
- Kokoro's Mandarin phoneme conventions (tone arrows after the nucleus, single-character affricates) are documented in `src/yayan/kokoro/__init__.py`.
- The reconstruction rules in `src/yayan/frontend/reconstructions.py` are a port of JavaScript from `nk2028/tshet-uinh-examples`; tests hold digests of the original output, so a failing digest means the port diverged.
- `src/yayan/ipa/features.py` came from phonon. The 18D encoder ignores `ˤ`, the non-syllabic mark and RTR, so Division II vowels in `unt` get the same vector as their plain counterparts. It also has no tone dimensions.
- Manifest format shared by `probe_kokoro.py`, `speak.py` and `eval_per.py`: a JSON list of objects with at least `ipa` and `wav` (relative to the manifest).
- Scoring counts an affricate as two phones (stop + fricative), because the recognizer emits no syllable boundaries and a coda stop before a sibilant onset would otherwise look like an affricate.
- Probe with a carrier phrase (the default in `probe_kokoro.py`): stock Kokoro's isolated syllables are much worse than its connected speech, for phones and for tone. Judge scores against the real-speech floor (about 17% PER in words, 25% isolated), not against zero.
- Tone scoring (`src/yayan/eval/tone.py`) uses per-symbol durations from Kokoro (`KokoroSynthesizer` returns spans; one frame is 25 ms). All thresholds are in `ToneRule`. It depends on `praat-parselmouth`, which is GPL-3.0-or-later and sits only in the `eval` extra.
