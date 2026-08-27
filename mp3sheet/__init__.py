"""mp3sheet - pull the parts out of a music file and turn them into MIDI.

Typical use:

    >>> import mp3sheet
    >>> mp3sheet.to_midi("song.mp3", "song.mid")

Or step by step, when you want control over each stage:

    >>> stems = mp3sheet.separate("song.mp3")
    >>> mp3sheet.detect_instruments("song.mp3", stems=stems)
    >>> bass = mp3sheet.transcribe_monophonic(stems["bass"], fmin=35, fmax=400)
    >>> mp3sheet.write_midi(bass, "bass.mid")
"""

from .audio import Audio, load
from .instruments import Instrument, describe_timbre, detect_instruments
from .melody import chord_symbols, extract_bassline, extract_melody, split_hands
from .midi import GM_PROGRAMS, read_midi, track_to_midi, write_midi
from .notes import Note, Track, Transcription, hz_to_midi, midi_to_hz, note_name
from .pipeline import AnalysisOptions, analyze, to_midi
from .rhythm import Beats, detect_beats, estimate_key, quantize, quantize_track
from .separate import available_backends, separate, write_stems
from .transcribe import (
    transcribe,
    transcribe_drums,
    transcribe_monophonic,
    transcribe_polyphonic,
)

__version__ = "0.1.0"

__all__ = [
    # containers
    "Audio", "Note", "Track", "Transcription", "Beats", "Instrument",
    # loading
    "load",
    # stage 1: separation
    "separate", "write_stems", "available_backends",
    # stage 2: instrument identification
    "detect_instruments", "describe_timbre",
    # stage 3: note detection
    "transcribe", "transcribe_monophonic", "transcribe_polyphonic", "transcribe_drums",
    # stage 4: musical structure
    "detect_beats", "quantize", "quantize_track", "estimate_key",
    "extract_melody", "extract_bassline", "split_hands", "chord_symbols",
    # stage 5: MIDI
    "write_midi", "read_midi", "track_to_midi", "GM_PROGRAMS",
    # all of the above at once
    "analyze", "to_midi", "AnalysisOptions",
    # helpers
    "hz_to_midi", "midi_to_hz", "note_name",
    "__version__",
]
