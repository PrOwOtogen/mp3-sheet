"""Core data structures: notes, tracks and whole transcriptions.

Everything downstream (melody extraction, quantisation, MIDI export) speaks in
terms of :class:`Note` objects, so backends can be swapped freely.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Iterable, Iterator, Sequence

__all__ = [
    "Note",
    "Track",
    "Transcription",
    "dedupe",
    "hz_to_midi",
    "merge_tracks",
    "midi_to_hz",
    "note_name",
]

_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_to_midi(freq: float) -> float:
    """Convert a frequency in Hz to a (fractional) MIDI note number."""
    if freq <= 0:
        raise ValueError("frequency must be positive")
    return 69.0 + 12.0 * math.log2(freq / 440.0)


def midi_to_hz(pitch: float) -> float:
    """Convert a (fractional) MIDI note number to Hz."""
    return 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))


def note_name(pitch: int) -> str:
    """Return scientific pitch notation, e.g. ``60`` -> ``"C4"``."""
    pitch = int(round(pitch))
    return f"{_NAMES[pitch % 12]}{pitch // 12 - 1}"


@dataclass(slots=True)
class Note:
    """A single detected note event.

    Times are in seconds, ``pitch`` is a MIDI note number and ``velocity`` is
    the MIDI 1..127 range. ``confidence`` is whatever the detector reported,
    normalised to 0..1, and is kept around so callers can filter later.
    """

    start: float
    end: float
    pitch: int
    velocity: int = 80
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"note ends before it starts: {self.start} > {self.end}")
        self.pitch = int(max(0, min(127, round(self.pitch))))
        self.velocity = int(max(1, min(127, round(self.velocity))))

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def name(self) -> str:
        return note_name(self.pitch)

    def shifted(self, seconds: float) -> "Note":
        return replace(self, start=self.start + seconds, end=self.end + seconds)

    def transposed(self, semitones: int) -> "Note":
        return replace(self, pitch=self.pitch + semitones)


@dataclass(slots=True)
class Track:
    """A named stream of notes, usually one instrument."""

    name: str = "track"
    notes: list[Note] = field(default_factory=list)
    #: General MIDI program number (0-127). ``None`` leaves the default piano.
    program: int | None = None
    #: MIDI channel 9 is the percussion channel; set for drum tracks.
    is_drum: bool = False

    def __iter__(self) -> Iterator[Note]:
        return iter(self.notes)

    def __len__(self) -> int:
        return len(self.notes)

    @property
    def duration(self) -> float:
        return max((n.end for n in self.notes), default=0.0)

    def sorted(self) -> "Track":
        """Return a copy with notes ordered by (start, pitch)."""
        return replace(self, notes=sorted(self.notes, key=lambda n: (n.start, n.pitch)))

    def filter_confidence(self, threshold: float) -> "Track":
        return replace(self, notes=[n for n in self.notes if n.confidence >= threshold])

    def filter_duration(self, min_seconds: float) -> "Track":
        return replace(self, notes=[n for n in self.notes if n.duration >= min_seconds])

    def transposed(self, semitones: int) -> "Track":
        return replace(self, notes=[n.transposed(semitones) for n in self.notes])

    def pitch_range(self) -> tuple[int, int] | None:
        if not self.notes:
            return None
        pitches = [n.pitch for n in self.notes]
        return min(pitches), max(pitches)


@dataclass(slots=True)
class Transcription:
    """The full result of analysing one audio file."""

    tracks: list[Track] = field(default_factory=list)
    tempo: float = 120.0
    beats: list[float] = field(default_factory=list)
    downbeats: list[float] = field(default_factory=list)
    time_signature: tuple[int, int] = (4, 4)
    key: str | None = None
    source: str | None = None

    def __iter__(self) -> Iterator[Track]:
        return iter(self.tracks)

    def __len__(self) -> int:
        return len(self.tracks)

    def track(self, name: str) -> Track | None:
        """Look up a track by name (case-insensitive)."""
        target = name.lower()
        for tr in self.tracks:
            if tr.name.lower() == target:
                return tr
        return None

    @property
    def notes(self) -> list[Note]:
        """Every note across every track, in time order."""
        return sorted(
            (n for tr in self.tracks for n in tr.notes), key=lambda n: (n.start, n.pitch)
        )

    @property
    def duration(self) -> float:
        return max((tr.duration for tr in self.tracks), default=0.0)

    def summary(self) -> str:
        lines = [
            f"source:    {self.source or '<memory>'}",
            f"tempo:     {self.tempo:.1f} BPM  ({self.time_signature[0]}/{self.time_signature[1]})",
            f"key:       {self.key or 'unknown'}",
            f"duration:  {self.duration:.1f}s   beats: {len(self.beats)}",
            f"tracks:    {len(self.tracks)}",
        ]
        for tr in self.tracks:
            rng = tr.pitch_range()
            span = f"{note_name(rng[0])}-{note_name(rng[1])}" if rng else "-"
            lines.append(f"  - {tr.name:<12} {len(tr.notes):>5} notes  {span}")
        return "\n".join(lines)


def merge_tracks(tracks: Iterable[Track], name: str = "merged") -> Track:
    """Flatten several tracks into one, keeping note order."""
    tracks = list(tracks)
    notes = sorted(
        (n for tr in tracks for n in tr.notes), key=lambda n: (n.start, n.pitch)
    )
    program = next((tr.program for tr in tracks if tr.program is not None), None)
    return Track(name=name, notes=notes, program=program)


def dedupe(notes: Sequence[Note], tolerance: float = 0.03) -> list[Note]:
    """Drop notes that repeat the same pitch within ``tolerance`` seconds."""
    kept: list[Note] = []
    last_by_pitch: dict[int, Note] = {}
    for note in sorted(notes, key=lambda n: (n.start, n.pitch)):
        previous = last_by_pitch.get(note.pitch)
        if previous is not None and note.start - previous.end < tolerance:
            # Extend the earlier note rather than emitting a stuttered repeat.
            previous.end = max(previous.end, note.end)
            continue
        kept.append(note)
        last_by_pitch[note.pitch] = note
    return kept
