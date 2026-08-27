import numpy as np

from mp3sheet.audio import Audio
from mp3sheet.instruments import describe_timbre, detect_instruments

from conftest import SR, tone


def test_timbre_features_are_all_reported(scale):
    features = describe_timbre(scale)
    assert set(features) == {
        "centroid_hz", "rolloff_hz", "flatness", "percussivity", "attack",
        "pitch_hz", "voiced_ratio",
    }


def test_a_pure_tone_reads_as_tonal_not_noisy(scale):
    features = describe_timbre(scale)
    assert features["flatness"] < 0.1
    assert features["percussivity"] < 0.5


def test_noise_reads_as_noisy():
    rng = np.random.default_rng(2)
    noise = Audio((0.3 * rng.standard_normal(SR * 2)).astype(np.float32), SR)
    assert describe_timbre(noise)["flatness"] > 0.3


def test_a_low_tone_reports_a_low_centroid():
    low = Audio(tone(36, 2.0).astype(np.float32), SR)
    high = Audio(tone(84, 2.0).astype(np.float32), SR)
    assert describe_timbre(low)["centroid_hz"] < describe_timbre(high)["centroid_hz"]


def test_pitch_tracking_finds_the_right_register():
    from mp3sheet.notes import midi_to_hz

    audio = Audio(tone(57, 2.0).astype(np.float32), SR)  # A3, 220 Hz
    assert abs(describe_timbre(audio)["pitch_hz"] - midi_to_hz(57)) < 12


def test_very_short_input_returns_zeroed_features():
    tiny = Audio(np.zeros(100, dtype=np.float32), SR)
    assert set(describe_timbre(tiny).values()) == {0.0}


def test_detects_something_in_a_real_mix(beat_loop):
    found = detect_instruments(beat_loop)
    assert found, "no instruments detected at all"
    assert all(0.0 <= i.confidence <= 1.0 for i in found)
    # Results come back loudest first.
    assert [i.confidence for i in found] == sorted(
        (i.confidence for i in found), reverse=True
    )


def test_a_percussion_loop_is_routed_to_the_drum_detector(beat_loop):
    found = detect_instruments(beat_loop)
    assert "drums" in {i.kind for i in found}


def test_a_bass_tone_is_routed_to_the_mono_detector():
    audio = Audio(np.tile(tone(36, 1.0), 3).astype(np.float32), SR)
    found = detect_instruments(audio)
    bass = next((i for i in found if i.stem == "bass"), None)
    assert bass is not None and bass.kind == "mono"


def test_silence_yields_no_instruments():
    silence = Audio(np.zeros(SR * 2, dtype=np.float32), SR)
    assert detect_instruments(silence) == []


def test_evidence_is_attached(beat_loop):
    for instrument in detect_instruments(beat_loop):
        assert "energy_share" in instrument.evidence
        assert "centroid_hz" in instrument.evidence
