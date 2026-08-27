"""Work out which instruments a recording contains.

There is no offline classifier bundled here, so detection works from acoustic
evidence: separate the mix into stems, ask which stems actually carry energy,
then read each surviving stem's timbre - register, brightness, attack sharpness
and how tonal it is - to put a more specific name on it than "other".

That is enough to route each stem to the right transcriber and to pick a
sensible General MIDI program, which is what the rest of the package needs. It
is not a fine-grained instrument recogniser: it will tell a plucked string part
from a sustained bowed one, not a Telecaster from a Les Paul.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import Audio, load
from .separate import separate

__all__ = ["Instrument", "detect_instruments", "describe_timbre"]


@dataclass(slots=True)
class Instrument:
    """One instrument believed to be present in the recording."""

    name: str
    confidence: float
    #: Which separated stem it was found in.
    stem: str
    #: Detector best suited to this instrument: mono, poly or drums.
    kind: str
    #: Raw features behind the call, handy for debugging or your own rules.
    evidence: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.name} ({self.confidence:.0%}, from {self.stem!r})"


def detect_instruments(
    source: Audio | str | Path,
    stems: dict[str, Audio] | None = None,
    min_energy: float = 0.02,
    backend: str = "auto",
) -> list[Instrument]:
    """Identify the instruments present, loudest first.

    Args:
        source: Audio or path to the full mix.
        stems: Pre-computed stems, to avoid separating twice. When omitted,
            :func:`~mp3sheet.separate.separate` is called.
        min_energy: A stem is considered silent below this share of the total
            RMS energy across all stems.
        backend: Separation backend to use if ``stems`` is not supplied.

    Returns:
        A list of :class:`Instrument`, sorted by confidence.

    Example:
        >>> for found in detect_instruments("song.mp3"):
        ...     print(found)
        bass (86%, from 'bass')
        drum kit (81%, from 'drums')
        vocals (64%, from 'vocals')
    """
    audio = source if isinstance(source, Audio) else load(source)
    if stems is None:
        stems = separate(audio, backend=backend)

    energies = {name: _rms(stem) for name, stem in stems.items()}
    total = sum(energies.values()) + 1e-12

    found: list[Instrument] = []
    for stem_name, stem in stems.items():
        share = energies[stem_name] / total
        if share < min_energy:
            continue
        features = describe_timbre(stem)
        name, kind = _label(stem_name, features)
        found.append(
            Instrument(
                name=name,
                confidence=float(np.clip(share * 2.0, 0.0, 1.0)),
                stem=stem_name,
                kind=kind,
                evidence=features | {"energy_share": round(share, 4)},
            )
        )

    found.sort(key=lambda i: i.confidence, reverse=True)
    return found


def describe_timbre(audio: Audio) -> dict[str, float]:
    """Summarise a signal's timbre as a handful of scalar features.

    Returns:
        ``centroid_hz`` (brightness), ``rolloff_hz`` (where 85% of the energy
        sits below), ``flatness`` (0 tonal .. 1 noisy), ``percussivity``
        (share of energy in transients), ``attack`` (mean onset sharpness),
        ``pitch_hz`` (median tracked pitch, 0 if unpitched) and
        ``voiced_ratio`` (share of frames with a clear pitch).
    """
    import librosa

    if len(audio.samples) < audio.sample_rate // 10:
        return dict.fromkeys(
            ("centroid_hz", "rolloff_hz", "flatness", "percussivity", "attack",
             "pitch_hz", "voiced_ratio"), 0.0
        )

    sr = audio.sample_rate
    stft = np.abs(librosa.stft(audio.samples, n_fft=2048, hop_length=512))
    harmonic, percussive = librosa.decompose.hpss(stft, margin=(1.0, 3.0))

    centroid = float(np.mean(librosa.feature.spectral_centroid(S=stft, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(S=stft, sr=sr, roll_percent=0.85)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=stft)))
    percussivity = float(percussive.sum() / (harmonic.sum() + percussive.sum() + 1e-9))

    onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(stft), sr=sr)
    attack = float(np.mean(np.maximum(np.diff(onset_env, prepend=onset_env[0]), 0)))

    pitch_hz, voiced_ratio = _median_pitch(audio)

    return {
        "centroid_hz": round(centroid, 1),
        "rolloff_hz": round(rolloff, 1),
        "flatness": round(flatness, 4),
        "percussivity": round(percussivity, 4),
        "attack": round(attack, 4),
        "pitch_hz": round(pitch_hz, 2),
        "voiced_ratio": round(voiced_ratio, 4),
    }


def _median_pitch(audio: Audio) -> tuple[float, float]:
    """Median tracked f0 in Hz and the fraction of confidently pitched frames.

    Uses plain YIN rather than pYIN: this only informs the register decision,
    and skipping pYIN's HMM decoding makes it roughly an order of magnitude
    faster over a whole song.
    """
    import librosa

    try:
        f0 = librosa.yin(
            audio.samples, fmin=50.0, fmax=2000.0, sr=audio.sample_rate,
            frame_length=2048, hop_length=512,
        )
    except Exception:  # noqa: BLE001 - yin can fail on near-silent input
        return 0.0, 0.0

    # YIN always returns a number, so gate on periodicity to find real pitch.
    periodicity = 1.0 - librosa.feature.spectral_flatness(
        y=audio.samples, n_fft=2048, hop_length=512
    )[0]
    length = min(len(f0), len(periodicity))
    f0, periodicity = f0[:length], periodicity[:length]

    usable = np.isfinite(f0) & (f0 > 0) & (periodicity > 0.9)
    if not usable.any():
        return 0.0, 0.0
    return float(np.median(f0[usable])), float(usable.mean())


def _label(stem: str, features: dict[str, float]) -> tuple[str, str]:
    """Map a stem plus its timbre onto ``(instrument_name, detector_kind)``."""
    centroid = features["centroid_hz"]
    flatness = features["flatness"]
    attack = features["attack"]
    pitch = features["pitch_hz"]
    percussivity = features["percussivity"]

    if stem == "drums":
        return "drum kit", "drums"

    if stem == "bass":
        # A bass that is mostly noise is usually kick bleed, not a played part.
        if flatness > 0.35:
            return "low percussion", "drums"
        return ("synth bass" if centroid > 400 else "bass"), "mono"

    if stem == "vocals":
        if features["voiced_ratio"] < 0.15:
            return "vocal-range residue", "mono"
        return ("choir" if flatness > 0.15 else "vocals"), "mono"

    # The "other" stem is whatever is left: keys, guitars, strings, synths.
    if percussivity > 0.45:
        return "percussive keys", "poly"
    if pitch and pitch < 200 and centroid < 800:
        return "low strings", "poly"
    if attack > 0.6 and centroid > 1500:
        return "guitar", "poly"
    if attack > 0.6:
        return "piano", "poly"
    if centroid > 2500:
        return "synth", "poly"
    if flatness < 0.02:
        return "strings", "poly"
    return "keys", "poly"


def _rms(audio: Audio) -> float:
    if audio.samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio.samples.astype(np.float64) ** 2)))
