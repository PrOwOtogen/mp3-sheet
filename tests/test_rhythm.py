import numpy as np
import pytest

from mp3sheet.notes import Note, Track, Transcription
from mp3sheet.rhythm import Beats, detect_beats, estimate_key, quantize, quantize_track


@pytest.fixture
def steady():
    """A perfect 120 BPM grid: beats every half second."""
    return Beats(tempo=120.0, beats=[i * 0.5 for i in range(9)], downbeats=[0.0, 2.0])


def test_detects_tempo_of_a_steady_loop(beat_loop):
    beats = detect_beats(beat_loop)
    # The loop is 120 BPM; half or double time is a defensible answer too.
    assert any(abs(beats.tempo - t) < 8 for t in (60, 120, 240)), beats.tempo


def test_detected_beats_are_evenly_spaced(beat_loop):
    beats = detect_beats(beat_loop)
    gaps = np.diff(beats.beats)
    assert gaps.std() < 0.05, f"beat spacing wobbles: {gaps}"


def test_grid_subdivides_each_beat(steady):
    grid = steady.grid(subdivisions=4)
    inside = grid[(grid >= 0.0) & (grid <= 4.0)]
    assert np.allclose(np.diff(inside), 0.125)


def test_grid_extends_before_the_first_beat():
    """Notes before the first detected beat need grid lines of their own."""
    beats = Beats(tempo=120.0, beats=[1.0, 1.5, 2.0], downbeats=[1.0])
    grid = beats.grid(subdivisions=4)
    assert grid.min() < 0.05, "grid does not reach the start of the file"


def test_grid_extends_past_the_last_beat():
    beats = Beats(tempo=120.0, beats=[0.0, 0.5, 1.0], downbeats=[0.0])
    assert beats.grid(subdivisions=4, until=3.0).max() >= 3.0


def test_quantize_snaps_notes_onto_the_grid(steady):
    track = Track("t", [Note(0.13, 0.61, 60), Note(0.62, 1.11, 64)])
    snapped = quantize_track(track, steady, subdivisions=4, strength=1.0)
    for note in snapped:
        assert min(abs(note.start - g) for g in steady.grid(4)) < 1e-6


def test_quantize_before_the_first_beat_does_not_pile_up():
    """The bug this guards: everything early snapping onto beat one."""
    beats = Beats(tempo=120.0, beats=[1.0, 1.5, 2.0, 2.5], downbeats=[1.0])
    track = Track("t", [Note(0.02, 0.24, 60), Note(0.26, 0.49, 62), Note(0.51, 0.74, 64)])
    snapped = quantize_track(track, beats, subdivisions=4, strength=1.0)
    starts = [round(n.start, 3) for n in snapped]
    assert len(set(starts)) == 3, f"notes collapsed onto one instant: {starts}"


def test_quantize_strength_zero_is_a_no_op(steady):
    track = Track("t", [Note(0.13, 0.61, 60)])
    snapped = quantize_track(track, steady, strength=0.0)
    assert snapped.notes[0].start == pytest.approx(0.13)


def test_quantize_never_produces_zero_length_notes(steady):
    track = Track("t", [Note(0.51, 0.52, 60)])
    snapped = quantize_track(track, steady, subdivisions=4, strength=1.0)
    assert snapped.notes[0].duration > 0


def test_quantize_leaves_the_input_alone(steady):
    track = Track("t", [Note(0.13, 0.61, 60)])
    quantize_track(track, steady, strength=1.0)
    assert track.notes[0].start == pytest.approx(0.13)


def test_quantize_whole_transcription(steady):
    result = Transcription(
        tracks=[Track("a", [Note(0.13, 0.61, 60)])], tempo=120.0, beats=steady.beats
    )
    assert quantize(result).tracks[0].notes[0].start == pytest.approx(0.125, abs=0.02)


def test_estimate_key_on_a_c_major_scale():
    track = Track("t", [Note(i * 0.5, i * 0.5 + 0.5, p)
                        for i, p in enumerate([60, 62, 64, 65, 67, 69, 71, 72])])
    assert estimate_key(track) == "C major"


def test_estimate_key_on_an_a_minor_triad_arpeggio():
    pitches = [57, 60, 64, 57, 60, 64, 62, 65, 69]
    track = Track("t", [Note(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate(pitches)])
    assert estimate_key(track).endswith("minor")


def test_estimate_key_of_nothing_is_none():
    assert estimate_key(Track("t", [])) is None
