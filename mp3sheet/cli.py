"""Command line interface: ``python -m mp3sheet ...``

Subcommands:

    info        what is in this file - tempo, key, instruments
    stems       write the separated instrument stems as WAV
    midi        full analysis to a multi-track MIDI file
    melody      just the lead line, as MIDI
    notes       print detected notes as text or CSV
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mp3sheet",
        description="Extract instruments and notes from a music file and write MIDI.",
    )
    parser.add_argument("--version", action="version", version=f"mp3sheet {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("input", type=Path, help="audio file (mp3, wav, flac, m4a...)")
        sub.add_argument(
            "--separation-backend", default="auto", choices=["auto", "demucs", "dsp"],
            help="how to split the mix into stems (default: auto)",
        )
        sub.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")

    info = subparsers.add_parser("info", help="report tempo, key and instruments")
    common(info)

    stems = subparsers.add_parser("stems", help="write separated stems as WAV files")
    common(stems)
    stems.add_argument("-o", "--out-dir", type=Path, default=Path("stems"))

    midi = subparsers.add_parser("midi", help="transcribe everything to a MIDI file")
    common(midi)
    midi.add_argument("-o", "--output", type=Path, help="output .mid (default: <input>.mid)")
    midi.add_argument("--no-quantize", action="store_true", help="keep the original timing")
    midi.add_argument(
        "--grid", type=int, default=4, metavar="N",
        help="quantise to N subdivisions per beat: 4=16ths, 3=triplets (default: 4)",
    )
    midi.add_argument(
        "--strength", type=float, default=0.8, metavar="F",
        help="quantise strength, 0=off .. 1=hard snap (default: 0.8)",
    )
    midi.add_argument("--no-drums", action="store_true", help="skip the drum track")
    midi.add_argument("--melody-track", action="store_true", help="add an extracted lead line")
    midi.add_argument("--tempo", type=float, help="tempo hint in BPM")
    midi.add_argument("--beats-per-bar", type=int, default=4)
    midi.add_argument(
        "--min-confidence", type=float, default=0.0, metavar="F",
        help="drop notes below this detector confidence, 0..1 (default: 0)",
    )

    melody = subparsers.add_parser("melody", help="extract just the lead line to MIDI")
    common(melody)
    melody.add_argument("-o", "--output", type=Path)
    melody.add_argument(
        "--from-stem", default="auto",
        help="stem to read the melody from: auto, vocals, other, bass (default: auto)",
    )
    melody.add_argument("--prefer", default="high", choices=["high", "low", "loud"])

    notes = subparsers.add_parser("notes", help="print detected notes")
    common(notes)
    notes.add_argument("--csv", type=Path, help="write CSV here instead of printing")
    notes.add_argument("--track", help="only this track")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"mp3sheet: no such file: {args.input}", file=sys.stderr)
        return 2

    try:
        return _dispatch(args)
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, KeyError) as error:
        print(f"mp3sheet: {error}", file=sys.stderr)
        return 1


def _dispatch(args: argparse.Namespace) -> int:
    from .audio import load

    progress = not args.quiet
    audio = load(args.input)

    if args.command == "stems":
        return _cmd_stems(args, audio, progress)
    if args.command == "info":
        return _cmd_info(args, audio, progress)
    if args.command == "melody":
        return _cmd_melody(args, audio, progress)

    from .pipeline import AnalysisOptions, analyze

    options = AnalysisOptions(
        separation_backend=args.separation_backend,
        quantize=not getattr(args, "no_quantize", False),
        subdivisions=getattr(args, "grid", 4),
        quantize_strength=getattr(args, "strength", 0.8),
        include_drums=not getattr(args, "no_drums", False),
        add_melody_track=getattr(args, "melody_track", False),
        beats_per_bar=getattr(args, "beats_per_bar", 4),
        tempo_hint=getattr(args, "tempo", None),
        min_confidence=getattr(args, "min_confidence", 0.0),
    )
    result = analyze(audio, options=options, progress=progress)

    if args.command == "midi":
        from .midi import write_midi

        output = args.output or args.input.with_suffix(".mid")
        write_midi(result, output)
        if progress:
            print(result.summary())
        print(f"wrote {output}")
        return 0

    if args.command == "notes":
        return _cmd_notes(args, result)

    raise ValueError(f"unhandled command {args.command!r}")


def _cmd_stems(args: argparse.Namespace, audio, progress: bool) -> int:
    from .separate import separate, write_stems

    if progress:
        print("[mp3sheet] separating stems")
    paths = write_stems(separate(audio, backend=args.separation_backend), args.out_dir)
    for name, path in paths.items():
        print(f"{name:<8} {path}")
    return 0


def _cmd_info(args: argparse.Namespace, audio, progress: bool) -> int:
    from .instruments import detect_instruments
    from .rhythm import detect_beats
    from .separate import available_backends, separate

    if progress:
        print("[mp3sheet] separating stems")
    stems = separate(audio, backend=args.separation_backend)

    if progress:
        print("[mp3sheet] analysing")
    beats = detect_beats(audio)
    instruments = detect_instruments(audio, stems=stems)

    print(f"file:      {args.input}")
    print(f"duration:  {audio.duration:.1f}s")
    print(f"tempo:     {beats.tempo:.1f} BPM  ({len(beats.beats)} beats)")
    print(f"backend:   {available_backends()[0]}")
    print("instruments:")
    for instrument in instruments:
        print(f"  {instrument.name:<20} {instrument.confidence:>4.0%}  "
              f"stem={instrument.stem:<7} detector={instrument.kind}")
    return 0


def _cmd_melody(args: argparse.Namespace, audio, progress: bool) -> int:
    from .melody import extract_melody
    from .midi import write_midi
    from .separate import separate
    from .transcribe import transcribe

    if progress:
        print("[mp3sheet] separating stems")
    stems = separate(audio, backend=args.separation_backend)

    stem_name = args.from_stem
    if stem_name == "auto":
        # Prefer a sung lead, fall back to whatever carries the harmony.
        stem_name = "vocals" if _rms(stems["vocals"]) > 0.01 else "other"
    if stem_name not in stems:
        raise KeyError(f"no stem named {stem_name!r}; have {sorted(stems)}")

    if progress:
        print(f"[mp3sheet] transcribing {stem_name}")
    track = transcribe(stems[stem_name], kind="auto")
    lead = extract_melody(track, prefer=args.prefer) if len(track) else track

    output = args.output or args.input.with_name(f"{args.input.stem}-melody.mid")
    write_midi(lead, output)
    print(f"wrote {output} ({len(lead)} notes)")
    return 0


def _cmd_notes(args: argparse.Namespace, result) -> int:
    tracks = result.tracks
    if args.track:
        found = result.track(args.track)
        if found is None:
            raise KeyError(f"no track named {args.track!r}; "
                           f"have {[t.name for t in result.tracks]}")
        tracks = [found]

    rows = [
        (track.name, f"{note.start:.3f}", f"{note.end:.3f}", note.name,
         str(note.pitch), str(note.velocity), f"{note.confidence:.3f}")
        for track in tracks
        for note in track.notes
    ]
    header = ("track", "start", "end", "note", "midi", "velocity", "confidence")

    if args.csv:
        with args.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"wrote {args.csv} ({len(rows)} notes)")
        return 0

    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))
    return 0


def _rms(audio) -> float:
    import numpy as np

    if audio.samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio.samples.astype(np.float64) ** 2)))


if __name__ == "__main__":
    raise SystemExit(main())
