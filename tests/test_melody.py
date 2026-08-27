import pytest

from mp3sheet.melody import chord_symbols, extract_bassline, extract_melody, split_hands
from mp3sheet.notes import Note, Track


@pytest.fixture
def block_chords():
    """C, F and G triads, one per second."""
    shapes = [[60, 64, 67], [65, 69, 72], [55, 59, 62]]
    notes = [
        Note(index * 1.0, index * 1.0 + 1.0, pitch)
        for index, shape in enumerate(shapes)
        for pitch in shape
    ]
    return Track("keys", notes)


def test_melody_is_monophonic(block_chords):
    lead = extract_melody(block_chords)
    for earlier, later in zip(lead.notes[:-1], lead.notes[1:]):
        assert earlier.end <= later.start + 1e-6


def test_melody_takes_the_top_voice(block_chords):
    lead = extract_melody(block_chords)
    assert [n.pitch for n in lead] == [67, 72, 62]


def test_bassline_takes_the_bottom_voice(block_chords):
    bass = extract_bassline(block_chords)
    assert [n.pitch for n in bass] == [60, 65, 55]


def test_interval_penalty_smooths_the_line():
    """With a big leap penalty the line should stay near where it was."""
    notes = [
        Note(0.0, 1.0, 60), Note(0.0, 1.0, 64),
        Note(1.0, 2.0, 62), Note(1.0, 2.0, 96),   # an outlier two octaves up
    ]
    smooth = extract_melody(Track("t", notes), interval_penalty=5.0)
    assert 96 not in [n.pitch for n in smooth]


def test_low_penalty_follows_the_top_voice():
    notes = [
        Note(0.0, 1.0, 60), Note(0.0, 1.0, 64),
        Note(1.0, 2.0, 62), Note(1.0, 2.0, 96),
    ]
    leapy = extract_melody(Track("t", notes), interval_penalty=0.0)
    assert 96 in [n.pitch for n in leapy]


def test_repeated_pitches_are_merged():
    notes = [Note(0.0, 0.5, 60), Note(0.5, 1.0, 60), Note(1.0, 1.5, 60)]
    lead = extract_melody(Track("t", notes))
    assert len(lead) == 1
    assert lead.notes[0].duration == pytest.approx(1.5)


def test_melody_of_nothing_is_empty():
    assert len(extract_melody(Track("t", []))) == 0


def test_prefer_loud_picks_by_velocity():
    notes = [Note(0.0, 1.0, 60, velocity=120), Note(0.0, 1.0, 72, velocity=30)]
    assert [n.pitch for n in extract_melody(Track("t", notes), prefer="loud")] == [60]


def test_unknown_preference_is_rejected():
    with pytest.raises(ValueError, match="unknown preference"):
        extract_melody(Track("t", [Note(0, 1, 60)]), prefer="sideways")


def test_split_hands_divides_at_middle_c():
    track = Track("piano", [Note(0, 1, 48), Note(0, 1, 55), Note(0, 1, 64), Note(0, 1, 72)])
    right, left = split_hands(track, split_point=60)
    assert [n.pitch for n in right] == [64, 72]
    assert [n.pitch for n in left] == [48, 55]


def test_split_hands_adapts_when_one_side_would_be_empty():
    track = Track("piano", [Note(0, 1, 72), Note(0, 1, 76), Note(0, 1, 79)])
    right, left = split_hands(track, split_point=60)
    assert len(right) and len(left), "split point did not adapt"


def test_chord_symbols_names_triads(block_chords):
    labels = chord_symbols(block_chords, beats=[0.0, 1.0, 2.0, 3.0])
    assert [symbol for _, symbol in labels] == ["C", "F", "G"]


def test_chord_symbols_names_inversions():
    # C major with E in the bass.
    track = Track("t", [Note(0, 1, 64), Note(0, 1, 67), Note(0, 1, 72)])
    labels = chord_symbols(track, beats=[0.0, 1.0])
    assert labels == [(0.0, "C/E")]


def test_chord_symbols_names_sevenths():
    track = Track("t", [Note(0, 1, 60), Note(0, 1, 64), Note(0, 1, 67), Note(0, 1, 70)])
    assert chord_symbols(track, beats=[0.0, 1.0]) == [(0.0, "C7")]


def test_chord_symbols_skips_thin_textures():
    track = Track("t", [Note(0, 1, 60), Note(0, 1, 64)])
    assert chord_symbols(track, beats=[0.0, 1.0]) == []
