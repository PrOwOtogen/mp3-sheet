"""Audio loading and small signal helpers.

MP3 and other compressed formats need either a libsndfile new enough to decode
them or an ``ffmpeg`` binary; :func:`load` tries both and gives an actionable
error instead of a stack trace when neither is available.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["Audio", "load", "DEFAULT_SR"]

#: Sample rate used across the package. 22050 keeps the CQT cheap while still
#: covering every pitch a transcriber cares about.
DEFAULT_SR = 22050


@dataclass(slots=True)
class Audio:
    """Mono float32 samples plus their sample rate."""

    samples: np.ndarray
    sample_rate: int
    path: Path | None = None

    def __post_init__(self) -> None:
        self.samples = np.asarray(self.samples, dtype=np.float32)
        if self.samples.ndim != 1:
            raise ValueError("Audio.samples must be mono/1-D; use to_mono() first")

    def __len__(self) -> int:
        return int(self.samples.size)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def slice(self, start: float, end: float) -> "Audio":
        """Return the ``[start, end)`` second window as a new Audio."""
        a = max(0, int(start * self.sample_rate))
        b = min(len(self.samples), int(end * self.sample_rate))
        return Audio(self.samples[a:b], self.sample_rate, self.path)

    def normalized(self, peak: float = 0.98) -> "Audio":
        top = float(np.max(np.abs(self.samples))) if self.samples.size else 0.0
        if top <= 0:
            return self
        return Audio(self.samples * (peak / top), self.sample_rate, self.path)

    def write(self, path: str | Path) -> Path:
        """Write the samples out as a WAV file."""
        import soundfile as sf

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), self.samples, self.sample_rate)
        return path


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Average a ``(channels, n)`` or ``(n, channels)`` array down to mono."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        return samples
    axis = 0 if samples.shape[0] < samples.shape[1] else 1
    return samples.mean(axis=axis, dtype=np.float32)


def load(
    path: str | Path,
    sample_rate: int = DEFAULT_SR,
    offset: float = 0.0,
    duration: float | None = None,
) -> Audio:
    """Load any audio file as mono at ``sample_rate``.

    Args:
        path: Audio file (mp3, wav, flac, m4a, ogg...).
        sample_rate: Target rate; the signal is resampled if needed.
        offset: Skip this many seconds from the start.
        duration: Read at most this many seconds.

    Returns:
        An :class:`Audio` with float32 samples in roughly -1..1.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        import soundfile as sf

        with sf.SoundFile(str(path)) as handle:
            native_sr = handle.samplerate
            if offset:
                handle.seek(int(offset * native_sr))
            frames = -1 if duration is None else int(duration * native_sr)
            data = handle.read(frames, dtype="float32", always_2d=True)
        samples = to_mono(data.T)
    except Exception:  # noqa: BLE001 - fall through to the ffmpeg path
        samples, native_sr = _load_via_ffmpeg(path, offset, duration)

    if native_sr != sample_rate:
        import librosa

        samples = librosa.resample(samples, orig_sr=native_sr, target_sr=sample_rate)

    return Audio(np.ascontiguousarray(samples, dtype=np.float32), sample_rate, path)


def _load_via_ffmpeg(
    path: Path, offset: float, duration: float | None
) -> tuple[np.ndarray, int]:
    """Decode through ffmpeg to raw floats. Used when libsndfile refuses."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"Could not decode {path.name}. Install ffmpeg (apt install ffmpeg / "
            "brew install ffmpeg) or convert the file to WAV first."
        )

    sr = DEFAULT_SR
    cmd = [ffmpeg, "-v", "error", "-nostdin"]
    if offset:
        cmd += ["-ss", str(offset)]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]

    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to decode {path.name}: "
            f"{result.stderr.decode('utf-8', 'replace').strip()}"
        )
    return np.frombuffer(result.stdout, dtype=np.float32).copy(), sr


def frames_to_time(frames: np.ndarray, sample_rate: int, hop_length: int) -> np.ndarray:
    """Convert STFT frame indices to seconds."""
    return np.asarray(frames, dtype=float) * hop_length / sample_rate


def db_envelope(audio: Audio, hop_length: int = 512) -> np.ndarray:
    """Short-time loudness in dBFS, one value per frame."""
    frames = np.lib.stride_tricks.sliding_window_view(
        audio.samples, min(2048, len(audio.samples) or 1)
    )[::hop_length]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=-1) + 1e-12)
    return 20.0 * np.log10(rms)
