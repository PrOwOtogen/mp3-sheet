"""The one-call pipeline: audio in, transcription out.

:func:`analyze` runs the whole chain - separate, identify, transcribe, beat
track, quantise - and :func:`to_midi` writes the result. Every stage is also
available on its own if you want to swap one out.
"""

from __future__ import annotations

from pathlib import Path

from .audio import Audio, load
from .instruments import Instrument, detect_instruments
from .melody import extract_melody
from .midi import program_for, write_midi
from .notes import Track, Transcription
from .rhythm import detect_beats, estimate_key, quantize_track
from .separate import separate
from .transcribe import transcribe

__all__ = ["analyze", "to_midi", "AnalysisOptions"]


class AnalysisOptions:
    """Knobs for :func:`analyze`, grouped so the signature stays readable.

    Attributes:
        separation_backend: ``"auto"``, ``"demucs"`` or ``"dsp"``.
        transcription_backend: ``"auto"``, ``"basic-pitch"`` or ``"cqt"``.
        quantize: Snap notes to the beat grid.
        subdivisions: Grid resolution per beat when quantising.
        quantize_strength: 0 = keep the original timing, 1 = full snap.
        min_note_duration: Discard notes shorter than this (seconds).
        min_confidence: Discard notes the detector was less sure of than this.
        include_drums: Transcribe the drum stem.
        add_melody_track: Add a monophonic lead extracted from the busiest
            pitched track.
        beats_per_bar: Time-signature numerator.
        tempo_hint: Bias the beat tracker, in BPM.
    """

    def __init__(
        self,
        separation_backend: str = "auto",
        transcription_backend: str = "auto",
        quantize: bool = True,
        subdivisions: int = 4,
        quantize_strength: float = 0.8,
        min_note_duration: float = 0.06,
        min_confidence: float = 0.0,
        include_drums: bool = True,
        add_melody_track: bool = False,
        beats_per_bar: int = 4,
        tempo_hint: float | None = None,
    ) -> None:
        self.separation_backend = separation_backend
        self.transcription_backend = transcription_backend
        self.quantize = quantize
        self.subdivisions = subdivisions
        self.quantize_strength = quantize_strength
        self.min_note_duration = min_note_duration
        self.min_confidence = min_confidence
        self.include_drums = include_drums
        self.add_melody_track = add_melody_track
        self.beats_per_bar = beats_per_bar
        self.tempo_hint = tempo_hint


def analyze(
    source: Audio | str | Path,
    options: AnalysisOptions | None = None,
    stems: dict[str, Audio] | None = None,
    progress: bool = False,
) -> Transcription:
    """Analyse a music file end to end.

    The chain is: separate into stems, decide what instrument each stem holds,
    transcribe each with the detector that suits it, track the beat, then
    quantise onto the resulting grid.

    Args:
        source: Path to an audio file, or an :class:`~mp3sheet.audio.Audio`.
        options: See :class:`AnalysisOptions`; defaults are used if omitted.
        stems: Reuse stems you already separated.
        progress: Print each stage as it runs.

    Returns:
        A :class:`~mp3sheet.notes.Transcription` with one track per detected
        instrument, plus tempo, beats and key.

    Example:
        >>> result = analyze("song.mp3")
        >>> print(result.summary())
        >>> write_midi(result, "song.mid")
    """
    options = options or AnalysisOptions()
    audio = source if isinstance(source, Audio) else load(source)

    def step(message: str) -> None:
        if progress:
            print(f"[mp3sheet] {message}", flush=True)

    step("separating stems")
    if stems is None:
        stems = separate(audio, backend=options.separation_backend)

    step("identifying instruments")
    instruments = detect_instruments(audio, stems=stems)

    step("tracking beat")
    beats = detect_beats(
        audio, beats_per_bar=options.beats_per_bar, tempo_hint=options.tempo_hint
    )

    tracks: list[Track] = []
    for instrument in instruments:
        if instrument.kind == "drums" and not options.include_drums:
            continue
        step(f"transcribing {instrument.name}")
        track = _transcribe_instrument(stems[instrument.stem], instrument, options)
        if not track.is_drum:
            # Percussion hits are deliberately short; length is not evidence.
            track = track.filter_duration(options.min_note_duration)
        if options.min_confidence > 0:
            track = track.filter_confidence(options.min_confidence)
        if not track.notes:
            continue
        if options.quantize:
            track = quantize_track(
                track, beats, options.subdivisions, options.quantize_strength
            )
        tracks.append(track)

    if options.add_melody_track:
        lead = _pick_melody(tracks)
        if lead is not None:
            step("extracting melody")
            tracks.insert(0, extract_melody(lead))

    result = Transcription(
        tracks=tracks,
        tempo=beats.tempo,
        beats=beats.beats,
        downbeats=beats.downbeats,
        time_signature=beats.time_signature,
        source=str(audio.path) if audio.path else None,
    )
    pitched = [t for t in result.tracks if not t.is_drum]
    if pitched:
        from .notes import merge_tracks

        result.key = estimate_key(merge_tracks(pitched))
    return result


def _transcribe_instrument(
    stem: Audio, instrument: Instrument, options: AnalysisOptions
) -> Track:
    """Run the detector that matches this instrument and name the track."""
    kwargs: dict[str, object] = {"name": instrument.name}
    if instrument.kind == "poly":
        kwargs["backend"] = options.transcription_backend
        kwargs["min_duration"] = options.min_note_duration
    elif instrument.kind == "mono":
        kwargs["min_duration"] = options.min_note_duration
        if "bass" in instrument.name:
            # A bass rarely goes above the octave around middle C; bounding the
            # search stops pyin locking onto an upper partial.
            kwargs["fmin"], kwargs["fmax"] = 35.0, 400.0

    track = transcribe(stem, kind=instrument.kind, **kwargs)
    if not track.is_drum:
        track.program = program_for(instrument.name)
    return track


def _pick_melody(tracks: list[Track]) -> Track | None:
    """The pitched track with the most notes is the best melody candidate."""
    pitched = [t for t in tracks if not t.is_drum and t.notes]
    if not pitched:
        return None
    return max(pitched, key=lambda t: len(t.notes))


def to_midi(
    source: Audio | str | Path,
    path: str | Path,
    options: AnalysisOptions | None = None,
    progress: bool = False,
) -> Path:
    """Analyse an audio file and write the result straight to MIDI.

    Args:
        source: Audio file to convert.
        path: Destination ``.mid`` file.
        options: See :class:`AnalysisOptions`.
        progress: Print each stage as it runs.

    Returns:
        The path written.

    Example:
        >>> to_midi("song.mp3", "song.mid")
    """
    result = analyze(source, options=options, progress=progress)
    return write_midi(result, path)
