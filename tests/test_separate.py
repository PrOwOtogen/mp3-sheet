import numpy as np
import pytest

from mp3sheet.audio import Audio
from mp3sheet.separate import STEM_NAMES, available_backends, separate, write_stems

from conftest import SR, tone


@pytest.fixture
def layered():
    """A low bass note, a mid chord and regular noise transients."""
    rng = np.random.default_rng(1)
    length = int(SR * 3.0)
    samples = np.zeros(length, dtype=np.float32)
    samples[: len(tone(36, 3.0))] += tone(36, 3.0, 0.4)      # bass, ~65 Hz
    samples[: len(tone(64, 3.0))] += tone(64, 3.0, 0.2)      # mid chord tone
    hit = int(0.03 * SR)
    for index in range(12):
        start = int(index * 0.25 * SR)
        samples[start : start + hit] += (
            0.5 * rng.standard_normal(hit) * np.exp(-np.arange(hit) / 150)
        ).astype(np.float32)
    return Audio(samples, SR)


def test_dsp_backend_is_always_available():
    assert "dsp" in available_backends()


def test_produces_all_four_stems(layered):
    stems = separate(layered, backend="dsp")
    assert set(stems) == set(STEM_NAMES)


def test_stems_keep_the_original_length(layered):
    for stem in separate(layered, backend="dsp").values():
        assert len(stem) == len(layered)
        assert stem.sample_rate == layered.sample_rate


def test_bass_stem_holds_the_low_energy(layered):
    stems = separate(layered, backend="dsp")
    import librosa

    def centroid(audio):
        return float(np.mean(librosa.feature.spectral_centroid(
            y=audio.samples, sr=audio.sample_rate)))

    assert centroid(stems["bass"]) < centroid(stems["other"])
    assert centroid(stems["bass"]) < 300


def test_drums_stem_holds_the_transients(layered):
    stems = separate(layered, backend="dsp")
    import librosa

    def percussivity(audio):
        stft = np.abs(librosa.stft(audio.samples))
        harmonic, percussive = librosa.decompose.hpss(stft, margin=(1.0, 3.0))
        return float(percussive.sum() / (harmonic.sum() + percussive.sum() + 1e-9))

    assert percussivity(stems["drums"]) > percussivity(stems["bass"])


def test_stems_roughly_sum_back_to_the_input(layered):
    """The DSP backend is a masking split, so the parts should reconstruct."""
    stems = separate(layered, backend="dsp")
    total = sum(stem.samples for stem in stems.values())
    error = np.sqrt(np.mean((total - layered.samples) ** 2))
    reference = np.sqrt(np.mean(layered.samples ** 2))
    assert error / reference < 0.15


def test_can_request_a_subset(layered):
    stems = separate(layered, backend="dsp", stems=("bass", "drums"))
    assert set(stems) == {"bass", "drums"}


def test_requesting_a_missing_stem_raises(layered):
    with pytest.raises(KeyError, match="kazoo"):
        separate(layered, backend="dsp", stems=("kazoo",))


def test_unknown_backend_raises(layered):
    with pytest.raises(ValueError, match="unknown backend"):
        separate(layered, backend="magic")


def test_write_stems_creates_files(layered, tmp_path):
    paths = write_stems(separate(layered, backend="dsp"), tmp_path / "stems")
    for name, path in paths.items():
        assert path.exists() and path.stat().st_size > 0, name
