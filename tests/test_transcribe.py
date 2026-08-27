"""The detectors, checked against synthesised material with known content."""

import numpy as np
from collections import Counter

from mp3sheet.audio import Audio
from mp3sheet.notes import note_name
from mp3sheet.transcribe import (
    guess_kind,
    transcribe,
    transcribe_drums,
    transcribe_monophonic,
    transcribe_polyphonic,
)

from conftest import SR, chords, sequence


def test_monophonic_recovers_a_scale(scale):
    track = transcribe_monophonic(scale)
    assert [n.name for n in track] == ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]


def test_monophonic_note_timing_is_sane(scale):
    track = transcribe_monophonic(scale)
    for index, note in enumerate(track):
        assert abs(note.start - index * 0.35) < 0.06
        assert 0.25 < note.duration < 0.4


def test_monophonic_handles_silence():
    silence = Audio(np.zeros(SR, dtype=np.float32), SR)
    assert len(transcribe_monophonic(silence)) == 0


def test_monophonic_handles_empty_input():
    assert len(transcribe_monophonic(Audio(np.zeros(0, dtype=np.float32), SR))) == 0


def test_auto_range_does_not_change_the_result(scale):
    wide = transcribe_monophonic(scale, auto_range=False)
    narrow = transcribe_monophonic(scale, auto_range=True)
    assert [n.name for n in wide] == [n.name for n in narrow]


def test_polyphonic_recovers_each_chord(progression):
    track = transcribe_polyphonic(progression)
    expected = [[60, 64, 67], [62, 65, 69], [55, 59, 62], [60, 64, 67]]
    for index, shape in enumerate(expected):
        window = index * 0.6 + 0.3
        sounding = {n.pitch for n in track if n.start <= window < n.end}
        missing = set(shape) - sounding
        assert not missing, (
            f"chord {index} missing {[note_name(p) for p in sorted(missing)]}, "
            f"got {[note_name(p) for p in sorted(sounding)]}"
        )


def test_polyphonic_does_not_invent_octave_ghosts():
    """A single note must not produce its own octave as a second note."""
    track = transcribe_polyphonic(sequence([57], duration=1.0))
    pitches = {n.pitch for n in track}
    assert pitches == {57}, [note_name(p) for p in sorted(pitches)]


def test_polyphonic_does_not_invent_subharmonics():
    """Nor the octave below, which naive harmonic summation produces."""
    track = transcribe_polyphonic(sequence([72], duration=1.0))
    assert 60 not in {n.pitch for n in track}


def test_polyphonic_avoids_semitone_smearing():
    track = transcribe_polyphonic(sequence([64], duration=1.0))
    assert {63, 65} & {n.pitch for n in track} == set()


def test_drums_finds_every_hit(beat_loop):
    track = transcribe_drums(beat_loop)
    assert track.is_drum
    # 32 programmed hits; allow a little slack at the edges.
    assert 28 <= len(track) <= 34


def test_drums_separates_kicks_from_hats(beat_loop):
    """8 kicks on the downbeats, 24 hats in between."""
    track = transcribe_drums(beat_loop)
    counts = Counter(n.pitch for n in track)
    assert counts[36] >= 6, f"expected ~8 kicks, got {counts[36]}"
    assert counts[42] >= 20, f"expected ~24 hats, got {counts[42]}"
    # Nothing should have been called a snare or a tom here.
    assert counts[38] + counts[45] <= 2


def test_drum_hits_are_ordered_and_spaced(beat_loop):
    track = transcribe_drums(beat_loop)
    starts = [n.start for n in track]
    assert starts == sorted(starts)
    gaps = np.diff(starts)
    # The programmed grid is one hit every 0.25s.
    assert 0.2 < np.median(gaps) < 0.3


def test_guess_kind_separates_the_three_cases(scale, progression, beat_loop):
    assert guess_kind(scale) == "mono"
    assert guess_kind(progression) == "poly"
    assert guess_kind(beat_loop) == "drums"


def test_transcribe_dispatches_on_kind(scale):
    assert len(transcribe(scale, kind="mono")) == 8
    assert len(transcribe(scale, kind="auto")) == 8


def test_transcribe_rejects_unknown_kind(scale):
    import pytest

    with pytest.raises(ValueError, match="unknown kind"):
        transcribe(scale, kind="nonsense")
