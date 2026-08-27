import csv

import numpy as np
import pytest

from mp3sheet.audio import Audio
from mp3sheet.cli import main

from conftest import SR, tone


@pytest.fixture(scope="module")
def wav(tmp_path_factory):
    """A short mixed file on disk for the CLI to chew on."""
    length = int(SR * 3.0)
    mix = np.zeros(length, dtype=np.float32)
    for index, pitch in enumerate([36, 41, 43, 36, 36, 41]):
        start = int(index * 0.5 * SR)
        wave = tone(pitch, 0.5, 0.35)
        mix[start : start + len(wave)] += wave[: length - start]
    for index, pitch in enumerate([72, 74, 76, 77, 79, 77]):
        start = int(index * 0.5 * SR)
        wave = tone(pitch, 0.5, 0.25)
        mix[start : start + len(wave)] += wave[: length - start]
    path = tmp_path_factory.mktemp("audio") / "mix.wav"
    return Audio(mix / (np.max(np.abs(mix)) * 1.05), SR).write(path)


def test_info(wav, capsys):
    assert main(["info", str(wav), "-q"]) == 0
    out = capsys.readouterr().out
    assert "tempo:" in out and "instruments:" in out


def test_midi_writes_the_default_name(wav):
    assert main(["midi", str(wav), "-q"]) == 0
    assert wav.with_suffix(".mid").exists()


def test_midi_honours_output_flag(wav, tmp_path):
    target = tmp_path / "custom.mid"
    assert main(["midi", str(wav), "-o", str(target), "-q"]) == 0
    assert target.exists() and target.stat().st_size > 0


def test_midi_without_quantizing(wav, tmp_path):
    target = tmp_path / "loose.mid"
    assert main(["midi", str(wav), "-o", str(target), "--no-quantize", "-q"]) == 0
    assert target.exists()


def test_midi_without_drums(wav, tmp_path):
    from mp3sheet.midi import read_midi

    target = tmp_path / "nodrums.mid"
    assert main(["midi", str(wav), "-o", str(target), "--no-drums", "-q"]) == 0
    assert not any(t.is_drum for t in read_midi(target).tracks)


def test_stems(wav, tmp_path, capsys):
    out_dir = tmp_path / "stems"
    assert main(["stems", str(wav), "-o", str(out_dir), "-q"]) == 0
    assert {p.stem for p in out_dir.glob("*.wav")} == {"drums", "bass", "vocals", "other"}
    assert "bass" in capsys.readouterr().out


def test_melody(wav, tmp_path, capsys):
    target = tmp_path / "lead.mid"
    assert main(["melody", str(wav), "-o", str(target), "-q"]) == 0
    assert target.exists()
    assert "notes" in capsys.readouterr().out


def test_melody_rejects_an_unknown_stem(wav, capsys):
    assert main(["melody", str(wav), "--from-stem", "kazoo", "-q"]) == 1
    assert "kazoo" in capsys.readouterr().err


def test_notes_prints_a_table(wav, capsys):
    assert main(["notes", str(wav), "-q"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("track")
    assert "velocity" in out


def test_notes_writes_csv(wav, tmp_path):
    target = tmp_path / "notes.csv"
    assert main(["notes", str(wav), "--csv", str(target), "-q"]) == 0
    with target.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"track", "start", "end", "note", "midi", "velocity"} <= set(rows[0])


def test_notes_can_filter_to_one_track(wav, capsys):
    main(["notes", str(wav), "-q"])
    first_track = capsys.readouterr().out.splitlines()[1].split()[0]
    assert main(["notes", str(wav), "--track", first_track, "-q"]) == 0
    body = capsys.readouterr().out.splitlines()[1:]
    assert all(line.startswith(first_track) for line in body if line.strip())


def test_notes_rejects_an_unknown_track(wav, capsys):
    assert main(["notes", str(wav), "--track", "tuba", "-q"]) == 1
    assert "tuba" in capsys.readouterr().err


def test_missing_file_exits_two(tmp_path, capsys):
    assert main(["info", str(tmp_path / "nope.wav")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_unknown_command_exits_two(tmp_path):
    with pytest.raises(SystemExit):
        main(["frobnicate", str(tmp_path / "x.wav")])
