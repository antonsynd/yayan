"""Tone-shape measurement on synthetic signals and hand-made F0 tracks."""

import numpy as np
import pytest

from yayan.eval.tone import (
    FALLING,
    LEVEL,
    RISING,
    UNDETERMINED,
    F0Track,
    agreement,
    measure_tone,
    rime_offset,
    syllable_type,
    track_f0,
)

RATE = 24_000
STEP = 0.005


def glide(start_hz, semitones, seconds=0.25, harmonics=10):
    """Harmonic tone gliding linearly in semitones, with silence around it."""
    t = np.arange(int(seconds * RATE)) / RATE
    hz = start_hz * 2 ** (semitones * t / seconds / 12)
    phase = 2 * np.pi * np.cumsum(hz) / RATE
    tone = sum(np.sin(k * phase) / k for k in range(1, harmonics + 1))
    silence = np.zeros(int(0.1 * RATE))
    return np.concatenate([silence, 0.2 * tone, silence])


def track(*hz):
    hz = np.concatenate([np.atleast_1d(h) for h in hz]).astype(float)
    return F0Track(np.arange(len(hz)) * STEP, hz)


def line(start_hz, semitones, frames):
    return start_hz * 2 ** (np.linspace(0, semitones, frames) / 12)


@pytest.mark.parametrize("harmonics", [1, 10])
@pytest.mark.parametrize("start_hz", [110, 220, 330])
@pytest.mark.parametrize(
    "semitones, shape", [(0, LEVEL), (1, LEVEL), (-1, LEVEL), (5, RISING), (-7, FALLING)]
)
def test_known_glides(start_hz, semitones, shape, harmonics):
    pytest.importorskip("parselmouth")
    measured = measure_tone(track_f0(glide(start_hz, semitones, harmonics=harmonics), RATE))
    assert measured.shape == shape
    # The skipped start is not measured, so the excursion is a little smaller.
    assert abs(measured.excursion_st - semitones) <= 0.3 * abs(semitones) + 0.2


def test_noise_silence_and_very_short_audio_are_undetermined():
    pytest.importorskip("parselmouth")
    noise = np.random.default_rng(0).normal(0, 0.1, RATE // 2)
    for audio in (noise, np.zeros(RATE // 2), np.zeros(10)):
        assert measure_tone(track_f0(audio, RATE)).shape == UNDETERMINED


def test_only_the_window_is_scored():
    joined = track(line(200, 6, 40), line(280, -8, 40))
    assert measure_tone(joined, 0, 0.2).shape == RISING
    assert measure_tone(joined, 0.2, 0.4).shape == FALLING


def test_octave_errors_are_folded():
    hz = line(220, 5, 50)
    hz[20:26] /= 2
    hz[40:43] *= 2
    clean, broken = measure_tone(track(line(220, 5, 50))), measure_tone(track(hz))
    assert broken.shape == RISING
    assert broken.excursion_st == pytest.approx(clean.excursion_st)


def test_creaky_tail_is_cut_off():
    creak = np.array([140, 0, 0, 120, 0, 0, 0, 0, 130, 0])
    measured = measure_tone(track(np.full(40, 220), np.zeros(8), creak))
    assert measured.shape == LEVEL
    assert measured.median_hz == pytest.approx(220)


def test_short_voiced_stretch_is_undetermined():
    measured = measure_tone(track(np.zeros(10), line(220, -6, 8), np.zeros(10)))
    assert measured.shape == UNDETERMINED
    assert measured.reason == "too short"
    assert measure_tone(track(0, 220, 0)).reason == "too short"


def test_dip_after_voiced_obstruent_is_not_a_rise():
    measured = measure_tone(track(line(185, 3, 8), np.full(40, 220)))
    assert measured.shape == LEVEL


def test_syllable_type():
    assert syllable_type("bˤak") == {"voiced_obstruent_onset": True, "stop_coda": True}
    assert syllable_type("dʑi") == {"voiced_obstruent_onset": True, "stop_coda": False}
    assert syllable_type("ŋwɑŋ") == {"voiced_obstruent_onset": False, "stop_coda": False}
    assert syllable_type("tək̚")["stop_coda"]


def test_rime_offset():
    assert rime_offset("ɣwɑ→ŋ") == 2
    assert rime_offset("m→") == 0


def test_agreement_keeps_undetermined_apart():
    result = agreement([(LEVEL, LEVEL), (RISING, LEVEL), (FALLING, UNDETERMINED)])
    assert (result["agree"], result["scored"], result["undetermined"]) == (1, 2, 1)
    assert result["rate"] == 0.5
    assert result["confusion"][RISING][LEVEL] == 1


def test_bridge_records_where_each_syllable_is():
    pytest.importorskip("tshet_uinh")
    from yayan.frontend import to_ipa
    from yayan.kokoro.middle_chinese import to_kokoro

    vocab = set("abdeijklmnopstuwxzŋɑɕɖəɡɣɨɲʂʈʒʔʰʣʥʦʨꭧ→↗↘↓ ,.")
    for options in ({}, {"syllable_separator": " "}, {"tones": False}):
        result = to_kokoro(to_ipa("白日，依山盡。"), vocab, **options)
        assert "".join(s.char for s in result.syllables) == "白日依山盡"
        for s in result.syllables:
            piece = result.phonemes[s.start : s.end]
            assert piece and not set(piece) & set(" ,.")
            assert (s.arrow in piece) == options.get("tones", True)
        assert sum(s.end - s.start for s in result.syllables) == len(
            result.phonemes.translate({ord(c): None for c in " ,."})
        )


class _FakeModel:
    """Returns audio of the length KModel would, with fixed durations."""

    context_length = 512

    def __init__(self, durations):
        self.durations = np.array(durations)

    def __call__(self, phonemes, ref_s, speed, return_output=False):
        class Tensor(np.ndarray):
            def numpy(self):
                return np.asarray(self)

        class Output:
            audio = np.zeros(self.durations.sum() * 600, np.float32).view(Tensor)
            pred_dur = self.durations

        return Output if return_output else Output.audio


def _synth(durations):
    from yayan.kokoro.synth import KokoroSynthesizer

    synth = KokoroSynthesizer.__new__(KokoroSynthesizer)
    synth.model, synth.vocab = _FakeModel(durations), dict.fromkeys("ma→", 1)
    synth._voices = {"v": np.zeros((510, 1, 256))}
    return synth


def test_spans_come_from_predicted_durations():
    audio, spans = _synth([10, 4, 6, 2, 8]).synthesize_with_spans("ma→", "v")
    assert len(audio) == 30 * 600
    assert spans == [(0.175, 0.275), (0.275, 0.425), (0.425, 0.475)]


def test_spans_refuse_mismatched_durations():
    with pytest.raises(RuntimeError):
        _synth([10, 4, 6, 8]).synthesize_with_spans("ma→", "v")
    with pytest.raises(ValueError):
        _synth([1, 1, 1]).synthesize_with_spans("q", "v")
