"""MIDI export.

Everything the package detects ends up here: :func:`write_midi` turns a
:class:`~mp3sheet.notes.Transcription` (or a bare list of notes) into a
standard MIDI file that opens in any DAW or notation editor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from .notes import Note, Track, Transcription

__all__ = ["write_midi", "track_to_midi", "GM_PROGRAMS"]

_TICKS_PER_BEAT = 480
_DRUM_CHANNEL = 9

#: General MIDI program numbers for the instrument names this package uses.
GM_PROGRAMS = {
    "piano": 0, "keys": 0, "electric piano": 4, "organ": 19,
    "guitar": 24, "acoustic guitar": 25, "electric guitar": 27,
    "bass": 33, "acoustic bass": 32, "synth bass": 38,
    "strings": 48, "violin": 40, "cello": 42,
    "vocals": 52, "melody": 73, "choir": 52,
    "brass": 61, "trumpet": 56, "trombone": 57, "sax": 65,
    "flute": 73, "clarinet": 71, "synth": 81, "pad": 89, "other": 0,
}


def program_for(name: str) -> int:
    """Best-guess General MIDI program for an instrument name."""
    key = name.lower().strip()
    if key in GM_PROGRAMS:
        return GM_PROGRAMS[key]
    for candidate, program in GM_PROGRAMS.items():
        if candidate in key:
            return program
    return 0


def write_midi(
    source: Transcription | Track | Sequence[Note],
    path: str | Path,
    tempo: float | None = None,
    time_signature: tuple[int, int] | None = None,
    ticks_per_beat: int = _TICKS_PER_BEAT,
) -> Path:
    """Write notes to a Standard MIDI File.

    Accepts a whole :class:`~mp3sheet.notes.Transcription` (one MIDI track per
    instrument), a single :class:`~mp3sheet.notes.Track`, or a plain list of
    :class:`~mp3sheet.notes.Note`.

    Args:
        source: What to write.
        path: Destination ``.mid`` path; parent directories are created.
        tempo: Override the tempo in BPM. Defaults to the transcription's own
            tempo, or 120.
        time_signature: Override as ``(numerator, denominator)``.
        ticks_per_beat: MIDI time resolution.

    Returns:
        The path written.

    Example:
        >>> result = analyze("song.mp3")
        >>> write_midi(result, "song.mid")
    """
    import mido

    transcription = _as_transcription(source, tempo, time_signature)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    midi.tracks.append(_meta_track(transcription, ticks_per_beat))

    channel = 0
    for track in transcription.tracks:
        if not track.notes:
            continue
        if track.is_drum:
            assigned = _DRUM_CHANNEL
        else:
            if channel == _DRUM_CHANNEL:
                channel += 1
            assigned = channel
            channel += 1
        if assigned > 15:
            raise ValueError("more than 16 tracks: merge some before exporting")
        midi.tracks.append(
            track_to_midi(track, transcription.tempo, assigned, ticks_per_beat)
        )

    midi.save(str(path))
    return path


def _as_transcription(
    source: Transcription | Track | Sequence[Note],
    tempo: float | None,
    time_signature: tuple[int, int] | None,
) -> Transcription:
    """Normalise any accepted input into a Transcription."""
    if isinstance(source, Transcription):
        result = source
    elif isinstance(source, Track):
        result = Transcription(tracks=[source])
    else:
        notes = list(source)
        if notes and not isinstance(notes[0], Note):
            raise TypeError("expected a Transcription, Track or sequence of Note")
        result = Transcription(tracks=[Track(name="notes", notes=notes)])

    from dataclasses import replace

    changes = {}
    if tempo is not None:
        changes["tempo"] = float(tempo)
    if time_signature is not None:
        changes["time_signature"] = time_signature
    return replace(result, **changes) if changes else result


def _meta_track(transcription: Transcription, ticks_per_beat: int):
    """Tempo, time signature and key signature live on track 0."""
    import mido

    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name="mp3sheet", time=0))
    meta.append(
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(transcription.tempo), time=0)
    )
    numerator, denominator = transcription.time_signature
    meta.append(
        mido.MetaMessage(
            "time_signature", numerator=numerator, denominator=denominator, time=0
        )
    )
    key = _midi_key(transcription.key)
    if key:
        meta.append(mido.MetaMessage("key_signature", key=key, time=0))
    return meta


def _midi_key(key: str | None) -> str | None:
    """Convert ``"A minor"`` into mido's ``"Am"`` spelling."""
    if not key:
        return None
    parts = key.split()
    if len(parts) != 2:
        return None
    tonic, quality = parts
    tonic = tonic.replace("#", "#").replace("b", "b")
    return f"{tonic}m" if quality.startswith("min") else tonic


def track_to_midi(
    track: Track,
    tempo: float = 120.0,
    channel: int = 0,
    ticks_per_beat: int = _TICKS_PER_BEAT,
):
    """Build a single ``mido.MidiTrack`` from a track.

    Note on/off events are emitted in absolute time first, then converted to
    the delta times MIDI actually stores.
    """
    import mido

    midi_track = mido.MidiTrack()
    midi_track.append(mido.MetaMessage("track_name", name=track.name[:40], time=0))

    if not track.is_drum:
        program = track.program if track.program is not None else program_for(track.name)
        midi_track.append(
            mido.Message("program_change", program=program, channel=channel, time=0)
        )

    seconds_per_tick = 60.0 / (tempo * ticks_per_beat)

    events: list[tuple[int, int, int, int]] = []
    for note in track.notes:
        start = int(round(note.start / seconds_per_tick))
        end = max(int(round(note.end / seconds_per_tick)), start + 1)
        # Sort key 0 for note_off so a re-struck pitch releases before it restarts.
        events.append((end, 0, note.pitch, 0))
        events.append((start, 1, note.pitch, note.velocity))
    events.sort(key=lambda e: (e[0], e[1]))

    previous = 0
    for absolute, is_on, pitch, velocity in events:
        delta = absolute - previous
        previous = absolute
        midi_track.append(
            mido.Message(
                "note_on" if is_on else "note_off",
                note=pitch,
                velocity=velocity,
                channel=channel,
                time=delta,
            )
        )
    midi_track.append(mido.MetaMessage("end_of_track", time=0))
    return midi_track


def read_midi(path: str | Path) -> Transcription:
    """Read a MIDI file back into a :class:`Transcription`.

    Useful for round-tripping, testing, or re-quantising a file you exported
    earlier.
    """
    import mido

    midi = mido.MidiFile(str(path))
    tempo_us = 500000
    for message in midi:
        if message.type == "set_tempo":
            tempo_us = message.tempo
            break

    tracks: list[Track] = []
    for midi_track in midi.tracks:
        notes: list[Note] = []
        pending: dict[int, tuple[float, int]] = {}
        name, program, is_drum = "track", None, False
        time = 0.0
        for message in midi_track:
            time += mido.tick2second(message.time, midi.ticks_per_beat, tempo_us)
            if message.type == "track_name":
                name = message.name
            elif message.type == "program_change":
                program = message.program
                is_drum = message.channel == _DRUM_CHANNEL
            elif message.type == "note_on" and message.velocity > 0:
                pending[message.note] = (time, message.velocity)
                is_drum = is_drum or message.channel == _DRUM_CHANNEL
            elif message.type in ("note_off", "note_on"):
                started = pending.pop(message.note, None)
                if started is not None:
                    notes.append(
                        Note(start=started[0], end=time, pitch=message.note,
                             velocity=started[1])
                    )
        if notes:
            tracks.append(Track(name=name, notes=notes, program=program, is_drum=is_drum))

    return Transcription(tracks=tracks, tempo=mido.tempo2bpm(tempo_us), source=str(path))
