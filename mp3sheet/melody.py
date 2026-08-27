"""Melody and bass line extraction from polyphonic note data.

A polyphonic transcription is a cloud of overlapping notes. A melody is one
path through that cloud: at any moment exactly one note, chosen so the line
stays singable rather than jumping octaves between neighbouring notes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .notes import Note, Track

__all__ = ["extract_melody", "extract_bassline", "split_hands", "chord_symbols"]


def extract_melody(
    track: Track,
    prefer: str = "high",
    interval_penalty: float = 0.15,
    min_duration: float = 0.05,
    name: str = "melody",
) -> Track:
    """Pull a single monophonic line out of a polyphonic track.

    Notes are grouped into time slices where the sounding set does not change;
    then a Viterbi pass picks one note per slice, trading off how well the note
    matches ``prefer`` against how far it leaps from the previous choice. That
    is what stops the line flicking between an inner voice and the top note.

    Args:
        track: A polyphonic track, e.g. from
            :func:`~mp3sheet.transcribe.transcribe_polyphonic`.
        prefer: ``"high"`` picks the top voice (typical lead), ``"low"`` the
            bottom voice, ``"loud"`` the strongest note in each slice.
        interval_penalty: Cost per semitone of leap, against a preference
            score that runs 0..3 within each slice. At the default an octave
            leap costs about half of what fully matching ``prefer`` is worth,
            so the line follows the voice you asked for but still declines
            isolated jumps. Raise it for smoother, more stepwise lines.
        min_duration: Drop melody notes shorter than this after merging.
        name: Name for the returned track.

    Returns:
        A monophonic track whose notes never overlap.

    Example:
        >>> keys = transcribe_polyphonic("piano.wav")
        >>> lead = extract_melody(keys)
    """
    if not track.notes:
        return Track(name=name)

    slices = _slice_by_activity(track.notes)
    if not slices:
        return Track(name=name)

    chosen = _viterbi_path(slices, prefer, interval_penalty)
    merged = _merge_repeats(chosen)
    notes = [n for n in merged if n.duration >= min_duration]
    return Track(name=name, notes=notes, program=track.program)


def extract_bassline(track: Track, **kwargs) -> Track:
    """The lowest coherent voice - :func:`extract_melody` with ``prefer="low"``."""
    kwargs.setdefault("name", "bass")
    return extract_melody(track, prefer="low", **kwargs)


def _slice_by_activity(notes: list[Note]) -> list[tuple[float, float, list[Note]]]:
    """Cut the timeline wherever any note starts or stops."""
    edges = sorted({round(t, 4) for n in notes for t in (n.start, n.end)})
    slices: list[tuple[float, float, list[Note]]] = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            continue
        middle = (start + end) / 2
        sounding = [n for n in notes if n.start <= middle < n.end]
        if sounding:
            slices.append((start, end, sounding))
    return slices


def _viterbi_path(
    slices: list[tuple[float, float, list[Note]]],
    prefer: str,
    interval_penalty: float,
) -> list[Note]:
    """Least-cost path through the slices, one note each."""
    scores: list[np.ndarray] = []
    back: list[np.ndarray] = []
    previous_notes: list[Note] = []

    for index, (_, _, sounding) in enumerate(slices):
        local = np.array([_preference(n, sounding, prefer) for n in sounding])
        if index == 0:
            scores.append(local)
            back.append(np.zeros(len(sounding), dtype=int))
            previous_notes = sounding
            continue

        pitches = np.array([n.pitch for n in sounding], dtype=float)
        previous_pitches = np.array([n.pitch for n in previous_notes], dtype=float)
        # cost[i, j]: coming from previous note i into current note j.
        leap = np.abs(previous_pitches[:, None] - pitches[None, :])
        total = scores[-1][:, None] + local[None, :] - interval_penalty * leap

        best_previous = total.argmax(axis=0)
        scores.append(total[best_previous, np.arange(len(sounding))])
        back.append(best_previous)
        previous_notes = sounding

    # Walk the pointers back from the best final state.
    index = int(scores[-1].argmax())
    path: list[Note] = []
    for step in range(len(slices) - 1, -1, -1):
        start, end, sounding = slices[step]
        note = sounding[index]
        path.append(
            Note(start=start, end=end, pitch=note.pitch, velocity=note.velocity,
                 confidence=note.confidence)
        )
        index = int(back[step][index])
    path.reverse()
    return path


#: Score a slice's best-matching note receives; the worst receives 0.
_PREFERENCE_RANGE = 3.0


def _preference(note: Note, sounding: list[Note], prefer: str) -> float:
    """How much this note wants to be the melody, on a 0..3 scale.

    The score is normalised within each slice rather than measured in absolute
    semitones, so a wide voicing and a close one weigh the same against the
    leap penalty. Without that, the top note of a narrow chord would barely
    outscore its bottom note and the line would simply never move.
    """
    if prefer == "high":
        values = [n.pitch for n in sounding]
        value = note.pitch
    elif prefer == "low":
        values = [-n.pitch for n in sounding]
        value = -note.pitch
    elif prefer == "loud":
        values = [n.velocity for n in sounding]
        value = note.velocity
    else:
        raise ValueError(f"unknown preference {prefer!r}: expected high/low/loud")

    low, high = min(values), max(values)
    if high == low:
        return _PREFERENCE_RANGE
    return _PREFERENCE_RANGE * (value - low) / (high - low)


def _merge_repeats(notes: list[Note]) -> list[Note]:
    """Join consecutive slices that landed on the same pitch."""
    merged: list[Note] = []
    for note in notes:
        if merged and merged[-1].pitch == note.pitch and abs(merged[-1].end - note.start) < 1e-3:
            merged[-1].end = note.end
            merged[-1].velocity = max(merged[-1].velocity, note.velocity)
        else:
            merged.append(note)
    return merged


def split_hands(track: Track, split_point: int = 60) -> tuple[Track, Track]:
    """Divide a keyboard part into right and left hand tracks.

    The split point adapts: if one side would end up empty, the median pitch is
    used instead of ``split_point``.

    Returns:
        ``(right_hand, left_hand)``.
    """
    pitches = [n.pitch for n in track.notes]
    if pitches and (all(p >= split_point for p in pitches) or all(p < split_point for p in pitches)):
        split_point = int(np.median(pitches))

    right = [n for n in track.notes if n.pitch >= split_point]
    left = [n for n in track.notes if n.pitch < split_point]
    return (
        Track(name=f"{track.name} RH", notes=right, program=track.program),
        Track(name=f"{track.name} LH", notes=left, program=track.program),
    )


_TRIADS = {
    (0, 4, 7): "", (0, 3, 7): "m", (0, 3, 6): "dim", (0, 4, 8): "aug",
    (0, 5, 7): "sus4", (0, 2, 7): "sus2",
    (0, 4, 7, 10): "7", (0, 4, 7, 11): "maj7", (0, 3, 7, 10): "m7",
    (0, 3, 6, 10): "m7b5", (0, 4, 7, 9): "6", (0, 3, 7, 9): "m6",
}
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def chord_symbols(track: Track, beats: list[float]) -> list[tuple[float, str]]:
    """Label each beat span with a chord symbol, where one fits.

    Args:
        track: A polyphonic track.
        beats: Beat times from :func:`~mp3sheet.rhythm.detect_beats`.

    Returns:
        ``[(time, symbol)]``, only for spans that matched a known chord and
        that differ from the previous label.

    Example:
        >>> chord_symbols(keys, beats.beats)
        [(0.0, 'C'), (2.0, 'Am'), (4.0, 'F')]
    """
    labels: list[tuple[float, str]] = []
    previous: str | None = None

    for start, end in zip(beats[:-1], beats[1:]):
        sounding = [n for n in track.notes if n.start < end and n.end > start]
        if len(sounding) < 3:
            continue
        classes = sorted({n.pitch % 12 for n in sounding})
        bass = min(n.pitch for n in sounding) % 12

        symbol = _match_chord(classes, bass)
        if symbol and symbol != previous:
            labels.append((start, symbol))
            previous = symbol
    return labels


def _match_chord(classes: list[int], bass: int) -> str | None:
    """Try every rotation of the pitch-class set against the chord table."""
    for root in classes:
        shape = tuple(sorted((c - root) % 12 for c in classes))
        quality = _TRIADS.get(shape)
        if quality is None:
            continue
        symbol = f"{_PITCH_NAMES[root]}{quality}"
        if bass != root:
            symbol += f"/{_PITCH_NAMES[bass]}"
        return symbol
    return None
