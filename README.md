# yayan 雅言

Text-to-speech for reconstructed Middle Chinese (Qieyun system, c. 600 AD), with Old Chinese as a later goal.

No recordings of the language exist, so yayan does not learn it from audio. A deterministic front end turns characters into IPA from rhyme-book data, and a phoneme-input model ([Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)) speaks the IPA. The model is to be fine-tuned on living languages until it pronounces arbitrary IPA faithfully.

## Status

| Piece | State |
|---|---|
| Characters → Middle Chinese IPA | Working: five reconstructions, polyphone disambiguation |
| Stock Kokoro from raw phonemes | Working, as the un-fine-tuned baseline |
| Phone-error-rate evaluation | Working |
| Tone evaluation (F0 shape) | Working for direction in connected speech; not for register |
| Fine-tuning | Not started |
| Old Chinese | Stub only |

## Measurements so far

All on stock Kokoro, no fine-tuning. Phone error rate (PER) is from the ZIPA recognizer; "weighted" discounts near-misses by articulatory distance.

| What | PER | Weighted |
|---|---|---|
| Real human Mandarin syllables, isolated (recognizer floor) | about 25% | about 13% |
| Real human Mandarin, same syllables inside a word | 17% | 6% |
| Kokoro, plain Mandarin syllables, in a carrier phrase | 21% | 8% |
| Kokoro, Middle-Chinese-like probe syllables, in a carrier phrase | 53% | 27% |
| Kokoro, one Tang quatrain (登鸛雀樓) from the front end | 61% | 37% |

- Stock Kokoro degrades badly on isolated syllables (67% PER on plain Mandarin, against 21% in a carrier), so probing uses a carrier phrase by default. Carrier choice moves scores by about 10 points; compare only runs with the same carrier.
- The voice decides which phones come out. On the probe list, the Mandarin voice kept 0 of 9 voiced obstruents voiced; the Spanish voice kept 8 of 9 and also kept stop codas.
- Tone: in connected speech Kokoro follows the rising and falling arrows on Middle-Chinese-like syllables as well as Mandarin ones (36 of 36 each in a controlled grid); the level arrow is unreliable (17 of 36). The F0 method agrees with Kokoro's own Mandarin tones 79% of the time on held-out sentences, which is the practical ceiling. On isolated syllables the arrows barely matter.

## Setup

Python 3.11 or 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[frontend,kokoro,eval,dev]"
.venv/bin/python -m pytest
```

Model weights download on first use into `$HF_HOME`, which the scripts default to `.hf-cache/` in the repo.

## Use

```bash
# Characters -> IPA
.venv/bin/python scripts/hanzi_to_ipa.py 白日依山盡，黃河入海流。
.venv/bin/python scripts/hanzi_to_ipa.py --system panwuyun --tones 長安
.venv/bin/python scripts/hanzi_to_ipa.py --all 行        # every candidate reading

# Characters -> audio with stock Kokoro (writes output/speak/*.wav + manifest.json)
.venv/bin/python scripts/speak.py 白日依山盡，黃河入海流。
.venv/bin/python scripts/speak.py --dry-run 欲窮千里目    # phonemes only, no model

# Score audio against the intended IPA
.venv/bin/python scripts/eval_per.py output/speak/manifest.json

# Feed hand-written IPA syllables to stock Kokoro, each inside a carrier phrase
.venv/bin/python scripts/probe_kokoro.py [--input items.txt] [--voice ef_dora] [--isolated]

# Score tone shape (level / rising / falling) from F0
.venv/bin/python scripts/eval_tone.py output/speak/manifest.json
```

## Layout

| Path | Role |
|---|---|
| `src/yayan/frontend/` | Characters → IPA. Rhyme-book data from `tshet-uinh`; reconstruction rules ported from `nk2028/tshet-uinh-examples` |
| `src/yayan/frontend/tones.py` | The only place tone contours are defined; categories 平上去入 are data, contours are conjecture |
| `src/yayan/ipa/` | IPA tokenizer and 18D articulatory feature encoder, ported from phonon |
| `src/yayan/kokoro/` | Kokoro vocabulary, IPA → Kokoro symbol mapping, raw-phoneme synthesis |
| `src/yayan/kokoro/middle_chinese.py` | Lossy bridge into stock Kokoro; lists every substitution |
| `src/yayan/eval/` | ZIPA phone recognizer (ONNX), phone-error-rate scoring, F0 tone-shape scoring |

## Reconstructions

`unt` is the default (Division III written as medials). Also available: `unt_rtr`, `karlgren`, `wangli`, `panwuyun`. All five match the original JavaScript on every attested phonological position.

Polyphonic characters are resolved by reading the context with pypinyin and picking the Middle Chinese candidate whose regular Mandarin reflex is closest. On held-out regulated Tang verse this picks the right level/oblique reading 90.3% of the time, against 74.5% for taking the first entry. It is untested on prose and on 上 versus 去.

## What stock Kokoro cannot express

- No symbol for `ʑ`, `ʐ`, `ɦ`, the pharyngealisation mark `ˤ`, the non-syllabic mark, or the unreleased-stop mark. The bridge substitutes or drops these and reports it.
- Tone is written with Mandarin's arrows (→ ↗ ↘), so tone register is lost.
- A symbol being in the vocabulary does not mean it was trained: Kokoro's Mandarin G2P never emits `ʈ` or `ɖ`.

## Fine-tuning plan

Not started. Findings so far:

- Base recipe: fork [semidark/kikiri-tts](https://github.com/semidark/kikiri-tts) (Apache-2.0), a patched StyleTTS2 two-stage trainer. Kokoro's author publishes no training code.
- Training needs CUDA; the scripts hardcode it and no MPS training report was found.
- Kokoro has 63 unused vocabulary ids, so the missing symbols can be added without resizing the embedding table.
- The recipe's text cleaner silently skips unknown characters, so symbol coverage must be asserted before training.
- Proxy-language data: Mandarin (AISHELL-3), Cantonese (Common Voice) and Vietnamese are usable. Min Nan is small. Wu and Hakka have no adequate open corpus, and Wu is the main living source of the voiced obstruent series.

## Sources and licences

| Source | Licence |
|---|---|
| `tshet-uinh` rhyme-book data | MIT |
| `nk2028/tshet-uinh-examples` reconstruction rules | MIT |
| Kokoro-82M | Apache-2.0 |
| ZIPA recognizer | weights CC BY 4.0, code MIT |
| Unihan variant data | Unicode License v3 |

yayan itself is MIT.
