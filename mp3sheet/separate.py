"""Split a mixdown into per-instrument stems.

Two backends:

``demucs``
    Meta's Hybrid Transformer Demucs. Genuinely separates vocals / drums /
    bass / other. Needs ``pip install demucs`` (pulls in torch).

``dsp``
    A dependency-free fallback built on harmonic/percussive separation plus
    band-limited masking. It will not give you studio-clean stems, but it is
    enough to transcribe a bassline or isolate the percussive hits, and it
    runs anywhere in a second or two.

:func:`separate` picks demucs when it is importable and falls back to ``dsp``
otherwise, so calling code does not have to care.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .audio import Audio, load

__all__ = ["separate", "available_backends", "STEM_NAMES"]

#: Stem names the demucs 4-source models emit; the DSP backend mirrors them.
STEM_NAMES = ("drums", "bass", "vocals", "other")


def available_backends() -> list[str]:
    """Backends usable in this environment, best first."""
    backends = []
    try:  # pragma: no cover - depends on the machine
        import demucs.api  # noqa: F401

        backends.append("demucs")
    except Exception:  # noqa: BLE001
        pass
    backends.append("dsp")
    return backends


def separate(
    source: Audio | str | Path,
    backend: str = "auto",
    stems: tuple[str, ...] | None = None,
    model: str = "htdemucs",
) -> dict[str, Audio]:
    """Separate ``source`` into named stems.

    Args:
        source: An :class:`~mp3sheet.audio.Audio` or a path to load.
        backend: ``"auto"``, ``"demucs"`` or ``"dsp"``.
        stems: Restrict the result to these stem names.
        model: Demucs model name, ignored by the DSP backend.

    Returns:
        ``{stem_name: Audio}``, every stem the same length as the input.

    Example:
        >>> parts = separate("song.mp3")
        >>> parts["bass"].write("bass.wav")
    """
    audio = source if isinstance(source, Audio) else load(source)

    if backend == "auto":
        backend = available_backends()[0]

    if backend == "demucs":
        result = _separate_demucs(audio, model=model)
    elif backend == "dsp":
        result = _separate_dsp(audio)
    else:
        raise ValueError(f"unknown backend {backend!r}; try {available_backends()}")

    if stems is not None:
        missing = set(stems) - set(result)
        if missing:
            raise KeyError(f"backend {backend!r} produced no stem(s): {sorted(missing)}")
        result = {name: result[name] for name in stems}
    return result


# --------------------------------------------------------------------------- #
# demucs backend
# --------------------------------------------------------------------------- #
def _separate_demucs(audio: Audio, model: str) -> dict[str, Audio]:  # pragma: no cover
    """Run demucs. Requires the optional ``demucs`` extra."""
    import demucs.api
    import torch

    separator = demucs.api.Separator(model=model, progress=False)
    # Demucs wants (channels, samples) at its own sample rate.
    import librosa

    wave = librosa.resample(
        audio.samples, orig_sr=audio.sample_rate, target_sr=separator.samplerate
    )
    tensor = torch.from_numpy(np.stack([wave, wave]))
    _, sources = separator.separate_tensor(tensor, sr=separator.samplerate)

    out: dict[str, Audio] = {}
    for name, tensor_stem in sources.items():
        mono = tensor_stem.mean(dim=0).cpu().numpy()
        mono = librosa.resample(
            mono, orig_sr=separator.samplerate, target_sr=audio.sample_rate
        )
        out[name] = Audio(mono[: len(audio.samples)], audio.sample_rate, audio.path)
    return out


# --------------------------------------------------------------------------- #
# built-in DSP backend
# --------------------------------------------------------------------------- #
def _separate_dsp(audio: Audio) -> dict[str, Audio]:
    """Harmonic/percussive split, then carve the harmonic part by register.

    Percussive energy becomes ``drums``. The harmonic residue is split at
    roughly 250 Hz into ``bass`` and everything above; the upper band is
    further split into ``vocals`` (a soft mask around the vocal formant range
    weighted by spectral flatness) and ``other``.
    """
    import librosa

    sr = audio.sample_rate
    n_fft, hop = 2048, 512
    stft = librosa.stft(audio.samples, n_fft=n_fft, hop_length=hop)
    harmonic, percussive = librosa.decompose.hpss(stft, margin=(1.0, 3.0))

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bass_mask = _soft_lowpass(freqs, cutoff=250.0, width=80.0)[:, None]
    bass_spec = harmonic * bass_mask
    upper_spec = harmonic * (1.0 - bass_mask)

    # Vocals are broadly harmonic and sit in 180-4000 Hz; weight by how tonal
    # each frame is so sustained pads leak less into the vocal stem.
    band = _soft_bandpass(freqs, low=180.0, high=4000.0, width=120.0)[:, None]
    flatness = librosa.feature.spectral_flatness(S=np.abs(upper_spec), power=1.0)[0]
    tonality = np.clip(1.0 - flatness / (np.median(flatness) + 1e-9), 0.0, 1.0)
    vocal_mask = band * tonality[None, :]

    vocals_spec = upper_spec * vocal_mask
    other_spec = upper_spec * (1.0 - vocal_mask)

    length = len(audio.samples)

    def render(spec: np.ndarray) -> Audio:
        wave = librosa.istft(spec, hop_length=hop, n_fft=n_fft, length=length)
        return Audio(wave.astype(np.float32), sr, audio.path)

    return {
        "drums": render(percussive),
        "bass": render(bass_spec),
        "vocals": render(vocals_spec),
        "other": render(other_spec),
    }


def _soft_lowpass(freqs: np.ndarray, cutoff: float, width: float) -> np.ndarray:
    """A 0..1 mask that fades out over ``width`` Hz around ``cutoff``."""
    return 1.0 / (1.0 + np.exp((freqs - cutoff) / max(width, 1e-6)))


def _soft_bandpass(
    freqs: np.ndarray, low: float, high: float, width: float
) -> np.ndarray:
    return _soft_lowpass(freqs, high, width) * (1.0 - _soft_lowpass(freqs, low, width))


def write_stems(stems: dict[str, Audio], out_dir: str | Path) -> dict[str, Path]:
    """Write every stem to ``out_dir/<name>.wav`` and return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {name: audio.write(out_dir / f"{name}.wav") for name, audio in stems.items()}
