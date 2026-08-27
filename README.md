# mp3sheet

Take a music file apart: split it into instruments, detect what is playing,
work out the notes, and write a MIDI file.

```bash
mp3sheet midi song.mp3          # -> song.mid, one track per instrument
mp3sheet info song.mp3          # what's in there: tempo, key, instruments
mp3sheet melody song.mp3        # just the lead line
mp3sheet stems song.mp3         # the separated instrument tracks as WAV
mp3sheet notes song.mp3 --csv notes.csv
```

Or from Python:

```python
import mp3sheet

mp3sheet.to_midi("song.mp3", "song.mid")
```

## Install

```bash
pip install -e .
```

Core dependencies are numpy, scipy, librosa, soundfile and mido — no GPU, no
model downloads. MP3 and M4A need either a recent libsndfile or `ffmpeg` on
your PATH; WAV and FLAC work out of the box.

Two optional extras swap in stronger models where they are available:

```bash
pip install -e ".[demucs]"      # real neural stem separation (pulls in torch)
pip install -e ".[basicpitch]"  # Spotify's polyphonic transcription model
pip install -e ".[all]"
```

Nothing else changes when you install them — `separate()` and
`transcribe_polyphonic()` detect them and use them automatically. Without
them the built-in DSP paths run instead, which is why the package works
offline on a laptop.

## How it works

Five stages, each usable on its own:

```
audio ──▶ separate ──▶ identify ──▶ transcribe ──▶ quantise ──▶ MIDI
          (stems)     (instruments)   (notes)      (grid)
```

### 1. Separation — `separate()`

Splits the mix into `drums`, `bass`, `vocals` and `other`.

With the `demucs` extra installed this is Hybrid Transformer Demucs and the
stems are genuinely clean. Without it, the built-in `dsp` backend does a
harmonic/percussive split and then carves the harmonic part by register and
tonality. That fallback will not give you a solo vocal you would want to
listen to, but it isolates a bassline or a drum pattern well enough to
transcribe, and it runs in about a second.

```python
stems = mp3sheet.separate("song.mp3")        # {"drums": Audio, "bass": Audio, ...}
mp3sheet.write_stems(stems, "stems/")
```

### 2. Instrument identification — `detect_instruments()`

Asks which stems actually carry energy, then reads each one's timbre —
register, brightness, attack sharpness, how tonal it is — to put a more
specific name on it than "other", and to pick the right detector and General
MIDI program.

```python
for found in mp3sheet.detect_instruments("song.mp3"):
    print(found, "->", found.kind, found.evidence)
# bass (86%, from 'bass') -> mono {'centroid_hz': 142.3, ...}
# drum kit (81%, from 'drums') -> drums {...}
```

This is deliberately coarse. It distinguishes a plucked part from a bowed
one and a bass from a lead; it will not tell you the guitar was a Telecaster.
The `evidence` dict carries the raw features if you want to write sharper
rules for your own material.

### 3. Note detection — `transcribe*()`

Three detectors, because one voice and a piano chord are different problems:

**`transcribe_monophonic()`** — one voice at a time: a sung melody, a bass, a
sax. Uses probabilistic YIN, which tracks pitch to the cent. Two refinements
matter in practice: short voicing dropouts inside a held note are bridged, and
note boundaries are placed at detected onsets, which is the only way to tell
two repeated notes from one long one.

```python
bass = mp3sheet.transcribe_monophonic(stems["bass"], fmin=35, fmax=400)
```

**`transcribe_polyphonic()`** — chords and several voices at once. A plain CQT
lights up every harmonic of every note, so this runs iterative harmonic
subtraction: take the strongest candidate in each frame, record it, subtract
the partials it would have produced, repeat. Two guards remove the classic
false positives — a candidate needs real energy at its own fundamental (which
kills the ghost octave *below* a loud note), and each accepted peak clears its
semitone neighbours (which kills the CQT filter's skirt).

```python
keys = mp3sheet.transcribe_polyphonic(stems["other"], threshold=0.30)
```

**`transcribe_drums()`** — percussive onsets, classified onto General MIDI
drum voices by scoring their band energy rather than by fixed thresholds, so a
kick under a busy hi-hat pattern is still read as a kick.

```python
drums = mp3sheet.transcribe_drums(stems["drums"])
```

`transcribe(audio, kind="auto")` picks between them by inspecting the signal.

### 4. Musical structure

```python
beats  = mp3sheet.detect_beats("song.mp3")          # tempo, beats, downbeats
track  = mp3sheet.quantize_track(track, beats, subdivisions=4, strength=0.8)
key    = mp3sheet.estimate_key(track)               # "C major"
lead   = mp3sheet.extract_melody(keys, prefer="high")
bassln = mp3sheet.extract_bassline(keys)
rh, lh = mp3sheet.split_hands(keys)
chords = mp3sheet.chord_symbols(keys, beats.beats)  # [(0.0, "C"), (2.0, "Am")]
```

`extract_melody` is the interesting one. A polyphonic transcription is a cloud
of overlapping notes; a melody is one path through it. A Viterbi pass picks one
note per time slice, trading how well it matches `prefer` against how far it
leaps from the previous choice — which is what stops the line flickering
between the top voice and an inner one. Turn `interval_penalty` up for smoother
lines, down to follow wide intervals.

`quantize_track` snaps notes onto the beat grid; `strength=0.8` keeps a little
of the original feel, `strength=1.0` snaps hard. The grid is extrapolated
beyond the detected beats, so a pickup before beat one keeps its own timing
instead of collapsing onto the downbeat.

### 5. MIDI — `write_midi()`

Takes a whole `Transcription`, a single `Track`, or a bare list of `Note`.
Writes a type-1 file with a tempo map, key signature, one channel per
instrument, GM program changes, and drums on channel 10.

```python
mp3sheet.write_midi(result, "song.mid")
mp3sheet.write_midi(lead, "melody.mid", tempo=120)
result = mp3sheet.read_midi("song.mid")   # and back again
```

## Working with the results

Everything speaks in `Note` objects, so you can filter and reshape freely
before exporting:

```python
result = mp3sheet.analyze("song.mp3")

print(result.summary())
print(result.tempo, result.key, len(result.notes))

keys = result.track("keys")
clean = keys.filter_confidence(0.5).filter_duration(0.1)
mp3sheet.write_midi(clean.transposed(-12), "keys-down-an-octave.mid")
```

`analyze()` takes an `AnalysisOptions` if you want to steer it:

```python
result = mp3sheet.analyze("song.mp3", mp3sheet.AnalysisOptions(
    quantize=True,
    subdivisions=3,          # triplet grid
    quantize_strength=0.6,
    min_confidence=0.4,
    add_melody_track=True,
    tempo_hint=140,
), progress=True)
```

## What to expect

Automatic transcription is not a solved problem, and this is honest about
where it stands:

- **Bass lines and solo melodies come out well.** One clear voice is the case
  pitch tracking handles best.
- **Chords are usually right, dense arrangements less so.** The polyphonic
  detector is reliable up to three or four simultaneous voices in a reasonably
  clean stem. A loud full mix will lose inner voices.
- **A note doubled at the octave is often reported once.** Harmonic subtraction
  cannot distinguish the upper octave from the lower note's own partial.
  Lower `subtract_scale` towards 0.8 to recover more of them, at the cost of
  extra spurious notes.
- **Drums give you kick/snare/hat/tom/cymbal**, not a full kit transcription.
- **The `dsp` separation fallback leaks** between stems. Install the `demucs`
  extra if separation quality matters to your use case.
- **Output is a starting point, not a finished score.** Expect to clean it up
  in a DAW or notation editor.

Speed: roughly real time or better per stem on a laptop CPU. The first call in
a process is slower while librosa's numba kernels compile.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The test suite runs on synthesised audio with exact ground truth, so detector
regressions surface as a wrong note name rather than a judgement call. See
`examples/walkthrough.py` for every stage driven by hand.
