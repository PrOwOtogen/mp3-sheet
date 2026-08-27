import pytest

from mp3sheet.notes import Note, Track, Transcription, dedupe, hz_to_midi, midi_to_hz, note_name


def test_hz_midi_round_trip():
    for pitch in (21, 60, 69, 108):
        assert hz_to_midi(midi_to_hz(pitch)) == pytest.approx(pitch)


def test_a440_is_midi_69():
    assert hz_to_midi(440.0) == pytest.approx(69.0)
    assert midi_to_hz(69) == pytest.approx(440.0)


def test_note_names():
    assert note_name(60) == "C4"
    assert note_name(69) == "A4"
    assert note_name(21) == "A0"


def test_hz_to_midi_rejects_silence():
    with pytest.raises(ValueError):
        hz_to_midi(0.0)


def test_note_clamps_out_of_range_pitch():
    assert Note(0, 1, 200).pitch == 127
    assert Note(0, 1, -5).pitch == 0


def test_note_rejects_negative_duration():
    with pytest.raises(ValueError):
        Note(start=1.0, end=0.5, pitch=60)


def test_note_transpose_and_shift():
    note = Note(1.0, 2.0, 60)
    assert note.transposed(12).pitch == 72
    assert note.shifted(0.5).start == 1.5
    # The original is untouched.
    assert note.pitch == 60 and note.start == 1.0


def test_track_filters_are_non_destructive():
    track = Track("t", [Note(0, 0.02, 60, confidence=0.1), Note(0, 1.0, 64, confidence=0.9)])
    assert len(track.filter_duration(0.1)) == 1
    assert len(track.filter_confidence(0.5)) == 1
    assert len(track) == 2


def test_transcription_summary_and_lookup():
    result = Transcription(tracks=[Track("Piano", [Note(0, 1, 60)])], tempo=90.0)
    assert result.track("piano") is not None
    assert result.track("guitar") is None
    assert "90.0 BPM" in result.summary()
    assert result.duration == 1.0


def test_dedupe_merges_stuttered_repeats():
    merged = dedupe([Note(0.0, 0.5, 60), Note(0.51, 1.0, 60)], tolerance=0.05)
    assert len(merged) == 1
    assert merged[0].end == 1.0
