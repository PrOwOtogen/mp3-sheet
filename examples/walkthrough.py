"""Every stage of the pipeline, run by hand.

    python examples/walkthrough.py path/to/song.mp3

Use this as a template when you want to keep some stages and replace others -
your own separation model, your own note detector, your own quantisation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mp3sheet


def main(path: str) -> None:
    out_dir = Path(path).with_suffix("")
    out_dir.mkdir(exist_ok=True)

    # 1. Load. Anything ffmpeg or libsndfile can read, resampled to mono.
    audio = mp3sheet.load(path)
    print(f"loaded {audio.duration:.1f}s at {audio.sample_rate} Hz")

    # 2. Split the mix into instrument stems and keep them for listening.
    stems = mp3sheet.separate(audio)
    mp3sheet.write_stems(stems, out_dir / "stems")
    print(f"stems: {', '.join(stems)}")

    # 3. Ask what is actually playing, and which detector suits each part.
    for found in mp3sheet.detect_instruments(audio, stems=stems):
        print(f"  {found}  -> {found.kind} detector")

    # 4. Find the beat grid, so the notes have something to be quantised onto.
    beats = mp3sheet.detect_beats(audio)
    print(f"tempo: {beats.tempo:.1f} BPM, {len(beats.beats)} beats")

    # 5. Transcribe each stem with the detector that fits it.
    #    A bass is one voice at a time, so pYIN tracks it best; keys and
    #    guitars are polyphonic and need the CQT detector.
    bass = mp3sheet.transcribe_monophonic(
        stems["bass"], fmin=35, fmax=400, name="bass"
    )
    keys = mp3sheet.transcribe_polyphonic(stems["other"], name="keys")
    drums = mp3sheet.transcribe_drums(stems["drums"])
    print(f"notes: bass={len(bass)} keys={len(keys)} drums={len(drums)}")

    # 6. Pull a single melody line out of the polyphonic part.
    lead = mp3sheet.extract_melody(keys, prefer="high")

    # 7. Snap everything onto the grid so the piano roll reads cleanly.
    tracks = [
        mp3sheet.quantize_track(track, beats, subdivisions=4, strength=0.8)
        for track in (lead, keys, bass)
    ]
    tracks.append(drums)  # percussion is left where it was played

    # 8. Assemble and export.
    result = mp3sheet.Transcription(
        tracks=tracks,
        tempo=beats.tempo,
        beats=beats.beats,
        downbeats=beats.downbeats,
        source=path,
    )
    result.key = mp3sheet.estimate_key(keys)
    print(result.summary())

    for time, symbol in mp3sheet.chord_symbols(keys, beats.beats)[:8]:
        print(f"  {time:6.2f}s  {symbol}")

    mp3sheet.write_midi(result, out_dir / "full.mid")
    mp3sheet.write_midi(lead, out_dir / "melody.mid")
    mp3sheet.write_midi(bass, out_dir / "bass.mid")
    print(f"wrote MIDI to {out_dir}/")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
