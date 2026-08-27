"""End-to-end: a synthetic arrangement in, MIDI out."""

import numpy as np
import pytest

from mp3sheet.audio import Audio
from mp3sheet.midi import read_midi, write_midi
from mp3sheet.notes import note_name
from mp3sheet.pipeline import AnalysisOptions, analyze, to_midi

from conftest import SR, tone

#: The bass line written into the test arrangement, one note per beat.
BASS_LINE = [36, 36, 41, 41, 43, 43, 36, 36]
BPM = 120.0
BEAT = 60.0 / BPM


@pytest.fixture(scope="module")
def arrangement() -> Audio:
    """Bass, block chords, a lead line and a hi-hat pattern at 120 BPM."""
    length = int(SR * (len(BASS_LINE) * BEAT + 1.0))
    mix = np.zeros(length, dtype=np.float32)

    def place(wave, at):
        start = int(at * SR)
        end = min(start + len(wave), length)
        mix[start:end] += wave[: end - start]

    for index, pitch in enumerate(BASS_LINE):
        place(tone(pitch, BEAT, 0.35), index * BEAT)
    for index, shape in enumerate([[60, 64, 67], [65, 69, 72]]):
        for pitch in shape:
            place(tone(pitch, 2 * BEAT, 0.18), index * 4 * BEAT)
    for index, pitch in enumerate([72, 74, 76, 77, 79, 77, 76, 74]):
        place(tone(pitch, BEAT, 0.25), index * BEAT)

    rng = np.random.default_rng(3)
    hit = int(0.04 * SR)
    for index in range(16):
        burst = 0.06 * rng.standard_normal(hit) * np.exp(-np.arange(hit) / 200)
        place(burst.astype(np.float32), index * BEAT / 2)

    return Audio(mix / (np.max(np.abs(mix)) * 1.05), SR)


@pytest.fixture(scope="module")
def result(arrangement):
    return analyze(arrangement)


def test_produces_tracks(result):
    assert len(result.tracks) >= 2
    assert all(track.notes for track in result.tracks)


def test_finds_the_tempo(result):
    assert any(abs(result.tempo - t) < 12 for t in (BPM, BPM / 2, BPM * 2)), result.tempo


def test_finds_the_key(result):
    assert result.key == "C major"


def test_recovers_the_bass_line(result):
    bass = next((t for t in result.tracks if "bass" in t.name), None)
    assert bass is not None, [t.name for t in result.tracks]
    assert [n.name for n in bass] == [note_name(p) for p in BASS_LINE]


def test_notes_start_at_the_beginning_of_the_file(result):
    """Guards the quantiser snapping everything onto the first detected beat."""
    assert min(n.start for n in result.notes) < 0.15


def test_notes_are_spread_over_the_whole_file(result, arrangement):
    starts = sorted({round(n.start, 2) for n in result.notes})
    assert len(starts) > 8, "notes piled up on too few instants"
    assert max(starts) > arrangement.duration * 0.5


def test_drums_survive_the_duration_filter(arrangement):
    """Drum hits are short by design and must not be filtered out as noise."""
    result = analyze(arrangement, AnalysisOptions(min_note_duration=0.2))
    assert any(track.is_drum and track.notes for track in result.tracks)


def test_drums_can_be_switched_off(arrangement):
    result = analyze(arrangement, AnalysisOptions(include_drums=False))
    assert not any(track.is_drum for track in result.tracks)


def test_melody_track_is_added_on_request(arrangement):
    result = analyze(arrangement, AnalysisOptions(add_melody_track=True))
    melody = result.track("melody")
    assert melody is not None and melody.notes
    for earlier, later in zip(melody.notes[:-1], melody.notes[1:]):
        assert earlier.end <= later.start + 1e-6


def test_quantizing_snaps_starts_to_a_grid(arrangement):
    quantized = analyze(arrangement, AnalysisOptions(quantize=True, quantize_strength=1.0))
    loose = analyze(arrangement, AnalysisOptions(quantize=False))
    assert len({round(n.start, 3) for n in quantized.notes}) < len(
        {round(n.start, 3) for n in loose.notes}
    )


def test_confidence_filter_removes_notes(arrangement):
    strict = analyze(arrangement, AnalysisOptions(min_confidence=0.95))
    loose = analyze(arrangement, AnalysisOptions(min_confidence=0.0))
    assert len(strict.notes) < len(loose.notes)


def test_tracks_get_general_midi_programs(result):
    for track in result.tracks:
        if not track.is_drum:
            assert track.program is not None


def test_summary_mentions_every_track(result):
    summary = result.summary()
    for track in result.tracks:
        assert track.name in summary


def test_to_midi_writes_a_playable_file(arrangement, tmp_path):
    path = to_midi(arrangement, tmp_path / "out.mid")
    assert path.exists()
    back = read_midi(path)
    assert back.notes


def test_midi_round_trip_keeps_the_bass_line(result, tmp_path):
    back = read_midi(write_midi(result, tmp_path / "out.mid"))
    bass = next(t for t in back.tracks if "bass" in t.name)
    assert [n.name for n in bass] == [note_name(p) for p in BASS_LINE]


def test_analyze_accepts_a_path(arrangement, tmp_path):
    path = arrangement.write(tmp_path / "mix.wav")
    result = analyze(path)
    assert result.source == str(path)
    assert result.notes


def test_reuses_supplied_stems(arrangement):
    from mp3sheet.separate import separate

    stems = separate(arrangement)
    assert analyze(arrangement, stems=stems).notes


def test_silence_produces_an_empty_transcription():
    silence = Audio(np.zeros(SR * 3, dtype=np.float32), SR)
    result = analyze(silence)
    assert result.notes == []
