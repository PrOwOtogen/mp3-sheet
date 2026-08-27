"""Tempo, beat tracking and note quantisation.

Raw detected notes start wherever the performer played them. To get MIDI that
looks sane in a piano roll (and exports to readable notation) the note grid has
to be found first, then the notes snapped onto it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import Audio, load
from .notes import Note, Track, Transcription

__all__ = ["Beats", "detect_beats", "quantize_track", "quantize"]

#: Denominator -> subdivision of a beat. 4 = sixteenth notes at 4/4.
_DEFAULT_GRID = 4


@dataclass(slots=True)
class Beats:
    """Beat grid for a piece."""

    tempo: float
    beats: list[float]
    downbeats: list[float]
    time_signature: tuple[int, int] = (4, 4)

    @property
    def beat_duration(self) -> float:
        return 60.0 / self.tempo

    def grid(
        self, subdivisions: int = _DEFAULT_GRID, until: float | None = None
    ) -> np.ndarray:
        """Every grid line in seconds, at ``subdivisions`` per beat.

        The tracker only reports beats where it heard one, so the grid is
        extrapolated back to time 0 and forward to ``until`` at the local
        tempo. Without that, anything before the first detected beat would
        snap onto it and pile up at the same instant.

        Args:
            subdivisions: Grid lines per beat (4 = sixteenths, 3 = triplets).
            until: Extend the grid to at least this time, in seconds.
        """
        if len(self.beats) < 2:
            return np.asarray(self.beats, dtype=float)

        points: list[float] = []
        for start, end in zip(self.beats[:-1], self.beats[1:]):
            step = (end - start) / subdivisions
            points.extend(start + step * i for i in range(subdivisions))
        points.append(self.beats[-1])

        step = float(np.median(np.diff(self.beats))) / subdivisions
        if step <= 0:
            return np.asarray(points, dtype=float)

        before = np.arange(points[0] - step, -step / 2, -step)[::-1]
        after = np.array([])
        if until is not None and until > points[-1]:
            after = np.arange(points[-1] + step, until + step, step)
        return np.concatenate([before, np.asarray(points, dtype=float), after])


def detect_beats(
    source: Audio | str | Path,
    beats_per_bar: int = 4,
    tempo_hint: float | None = None,
) -> Beats:
    """Estimate tempo, beat positions and downbeats.

    Args:
        source: Audio or path. The full mix works better than a single stem.
        beats_per_bar: Numerator of the time signature.
        tempo_hint: Bias the tracker towards this BPM if you know it.

    Returns:
        A :class:`Beats` grid.

    Example:
        >>> beats = detect_beats("song.mp3")
        >>> beats.tempo, len(beats.beats)
    """
    import librosa

    audio = source if isinstance(source, Audio) else load(source)
    if len(audio.samples) < audio.sample_rate // 4:
        return Beats(tempo=tempo_hint or 120.0, beats=[], downbeats=[])

    onset_env = librosa.onset.onset_strength(
        y=audio.samples, sr=audio.sample_rate, hop_length=512
    )
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=audio.sample_rate,
        hop_length=512,
        start_bpm=tempo_hint or 120.0,
        units="frames",
    )
    beats = librosa.frames_to_time(
        beat_frames, sr=audio.sample_rate, hop_length=512
    ).tolist()
    tempo = float(np.atleast_1d(tempo)[0])

    downbeats = _pick_downbeats(onset_env, beat_frames, beats_per_bar, beats)
    return Beats(
        tempo=tempo,
        beats=beats,
        downbeats=downbeats,
        time_signature=(beats_per_bar, 4),
    )


def _pick_downbeats(
    onset_env: np.ndarray,
    beat_frames: np.ndarray,
    beats_per_bar: int,
    beats: list[float],
) -> list[float]:
    """Choose the bar phase whose beats carry the most onset energy."""
    if len(beats) < beats_per_bar:
        return beats[:1]

    strength = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
    scores = [float(strength[phase::beats_per_bar].mean()) for phase in range(beats_per_bar)]
    phase = int(np.argmax(scores))
    return beats[phase::beats_per_bar]


def quantize_track(
    track: Track,
    beats: Beats,
    subdivisions: int = _DEFAULT_GRID,
    strength: float = 1.0,
    min_duration_ticks: int = 1,
) -> Track:
    """Snap a track's notes onto the beat grid.

    Args:
        track: Track to quantise.
        beats: Grid from :func:`detect_beats`.
        subdivisions: Grid resolution per beat (4 = sixteenths, 3 = triplets).
        strength: 0 leaves timing untouched, 1 snaps fully to the grid, values
            in between keep some of the original feel.
        min_duration_ticks: Notes shorter than this many grid steps are
            stretched up to it rather than collapsing to zero length.

    Returns:
        A new track; the input is not modified.
    """
    grid = beats.grid(subdivisions, until=track.duration)
    if grid.size < 2 or not track.notes:
        return track

    step = float(np.median(np.diff(grid)))
    strength = float(np.clip(strength, 0.0, 1.0))

    quantized: list[Note] = []
    for note in track.notes:
        start = _snap(note.start, grid, strength)
        end = _snap(note.end, grid, strength)
        if end - start < min_duration_ticks * step:
            end = start + min_duration_ticks * step
        quantized.append(
            Note(
                start=start,
                end=end,
                pitch=note.pitch,
                velocity=note.velocity,
                confidence=note.confidence,
            )
        )
    from dataclasses import replace

    return replace(track, notes=quantized)


def _snap(time: float, grid: np.ndarray, strength: float) -> float:
    """Move ``time`` towards its nearest grid line by ``strength``."""
    nearest = float(grid[int(np.argmin(np.abs(grid - time)))])
    return time + strength * (nearest - time)


def quantize(
    transcription: Transcription,
    subdivisions: int = _DEFAULT_GRID,
    strength: float = 1.0,
) -> Transcription:
    """Quantise every track of a transcription onto its own beat grid."""
    from dataclasses import replace

    beats = Beats(
        tempo=transcription.tempo,
        beats=transcription.beats,
        downbeats=transcription.downbeats,
        time_signature=transcription.time_signature,
    )
    tracks = [quantize_track(tr, beats, subdivisions, strength) for tr in transcription.tracks]
    return replace(transcription, tracks=tracks)


def estimate_key(track: Track) -> str | None:
    """Guess the key from a track's pitch-class histogram.

    Uses Krumhansl-Schmuckler profiles correlated against the note durations,
    which is cheap and right often enough to set a sensible key signature.
    """
    if not track.notes:
        return None

    weights = np.zeros(12)
    for note in track.notes:
        weights[note.pitch % 12] += note.duration
    if weights.sum() <= 0:
        return None
    weights /= weights.sum()

    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    best_score, best_key = -2.0, None
    for tonic in range(12):
        rotated = np.roll(weights, -tonic)
        for profile, quality in ((major, "major"), (minor, "minor")):
            score = float(np.corrcoef(rotated, profile)[0, 1])
            if score > best_score:
                best_score, best_key = score, f"{names[tonic]} {quality}"
    return best_key
