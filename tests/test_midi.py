"""MIDI export, checked by reading the file back in."""

import mido
import pytest

from mp3sheet.midi import GM_PROGRAMS, program_for, read_midi, write_midi
from mp3sheet.notes import Note, Track, Transcription


@pytest.fixture
def result():
    return Transcription(
        tracks=[
            Track("piano", [Note(0.0, 0.5, 60), Note(0.5, 1.0, 64, velocity=100),
                            Note(0.5, 1.5, 67)]),
            Track("drums", [Note(0.0, 0.1, 36), Note(0.5, 0.6, 38)], is_drum=True),
        ],
        tempo=100.0,
        key="C major",
    )


def test_round_trip_preserves_notes(result, tmp_path):
    path = write_midi(result, tmp_path / "out.mid")
    back = read_midi(path)

    original = [(n.pitch, round(n.start, 2), round(n.end, 2)) for n in result.notes]
    restored = [(n.pitch, round(n.start, 2), round(n.end, 2)) for n in back.notes]
    assert restored == original


def test_round_trip_preserves_tempo_and_velocity(result, tmp_path):
    back = read_midi(write_midi(result, tmp_path / "out.mid"))
    assert back.tempo == pytest.approx(100.0, abs=0.5)
    assert {n.velocity for n in back.notes} == {80, 100}


def test_drum_track_lands_on_channel_ten(result, tmp_path):
    midi = mido.MidiFile(str(write_midi(result, tmp_path / "out.mid")))
    channels = {
        message.channel
        for track in midi.tracks
        for message in track
        if message.type == "note_on"
    }
    # Channel 9 is drums (MIDI channel 10, counting from one).
    assert 9 in channels
    assert 0 in channels


def test_meta_track_carries_tempo_and_key(result, tmp_path):
    midi = mido.MidiFile(str(write_midi(result, tmp_path / "out.mid")))
    types = {m.type for m in midi.tracks[0]}
    assert {"set_tempo", "time_signature", "key_signature"} <= types


def test_accepts_a_bare_track(tmp_path):
    path = write_midi(Track("lead", [Note(0, 1, 72)]), tmp_path / "lead.mid")
    assert read_midi(path).notes[0].pitch == 72


def test_accepts_a_bare_note_list(tmp_path):
    path = write_midi([Note(0, 1, 72), Note(1, 2, 74)], tmp_path / "notes.mid")
    assert len(read_midi(path).notes) == 2


def test_tempo_override(tmp_path):
    path = write_midi(Track("x", [Note(0, 1, 60)]), tmp_path / "x.mid", tempo=140)
    assert read_midi(path).tempo == pytest.approx(140.0, abs=0.5)


def test_restruck_pitch_releases_before_it_restarts(tmp_path):
    """Two back-to-back notes on one pitch must not leave a stuck note."""
    track = Track("x", [Note(0.0, 1.0, 60), Note(1.0, 2.0, 60)])
    midi = mido.MidiFile(str(write_midi(track, tmp_path / "x.mid")))
    sounding = 0
    for message in midi.tracks[1]:
        if message.type == "note_on" and message.velocity > 0:
            sounding += 1
        elif message.type in ("note_off",):
            sounding -= 1
        assert sounding <= 1, "the same pitch was on twice at once"
    assert sounding == 0


def test_program_lookup():
    assert program_for("bass") == GM_PROGRAMS["bass"]
    assert program_for("electric guitar") == GM_PROGRAMS["electric guitar"]
    # Unknown names fall back to substring matching, then to piano.
    assert program_for("lead vocals") == GM_PROGRAMS["vocals"]
    assert program_for("theremin") == 0


def test_too_many_tracks_is_rejected(tmp_path):
    result = Transcription(
        tracks=[Track(f"t{i}", [Note(0, 1, 60 + i)]) for i in range(20)]
    )
    with pytest.raises(ValueError, match="16 tracks"):
        write_midi(result, tmp_path / "big.mid")


def test_empty_tracks_are_skipped(tmp_path):
    result = Transcription(tracks=[Track("empty", []), Track("real", [Note(0, 1, 60)])])
    midi = mido.MidiFile(str(write_midi(result, tmp_path / "out.mid")))
    # Meta track plus the one track that had notes.
    assert len(midi.tracks) == 2
