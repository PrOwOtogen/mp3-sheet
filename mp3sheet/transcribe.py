"""Note detection: turn audio into :class:`~mp3sheet.notes.Note` events.

Three detectors, each suited to a different kind of signal:

* :func:`transcribe_monophonic` - one voice at a time (lead vocal, bass,
  sax, whistled melody). Uses probabilistic YIN, which tracks pitch to the
  cent and is far more reliable than spectral peak picking on a single voice.
* :func:`transcribe_polyphonic` - chords and multiple simultaneous voices
  (piano, guitar, full mix). Uses a constant-Q transform, harmonic summation
  to build a pitch salience map, octave-error suppression, then segments the
  activation matrix into notes.
* :func:`transcribe_drums` - percussive onsets mapped onto General MIDI drum
  voices by which frequency band the hit lives in.

:func:`transcribe` dispatches based on the stem name, which is what the
high-level pipeline uses. If the optional ``basic-pitch`` package is
installed it is preferred for polyphonic material.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import Audio, load
from .notes import Note, Track, hz_to_midi

__all__ = [
    "transcribe",
    "transcribe_monophonic",
    "transcribe_polyphonic",
    "transcribe_drums",
    "notes_from_activation",
]

_HOP = 256  # ~11.6 ms at 22.05 kHz
_FMIN_NOTE = "C1"
_N_BINS = 84  # seven octaves, C1..B7

#: General MIDI drum map for the bands the onset classifier separates.
_DRUM_MAP = {"kick": 36, "snare": 38, "hat": 42, "tom": 45, "cymbal": 49}


def transcribe(
    source: Audio | str | Path,
    kind: str = "auto",
    **kwargs,
) -> Track:
    """Transcribe audio into a :class:`~mp3sheet.notes.Track`.

    Args:
        source: Audio object or path.
        kind: ``"auto"``, ``"mono"``, ``"poly"`` or ``"drums"``. ``"auto"``
            inspects the signal: strongly percussive material goes to the
            drum detector, otherwise polyphony is estimated and mono/poly
            chosen accordingly.
        **kwargs: Passed through to the chosen detector.

    Returns:
        A track of detected notes, sorted by start time.
    """
    audio = source if isinstance(source, Audio) else load(source)

    if kind == "auto":
        kind = guess_kind(audio)

    if kind == "mono":
        return transcribe_monophonic(audio, **kwargs)
    if kind == "poly":
        return transcribe_polyphonic(audio, **kwargs)
    if kind == "drums":
        return transcribe_drums(audio, **kwargs)
    raise ValueError(f"unknown kind {kind!r}: expected auto/mono/poly/drums")


def guess_kind(audio: Audio) -> str:
    """Classify a signal as ``mono``, ``poly`` or ``drums``."""
    import librosa

    stft = np.abs(librosa.stft(audio.samples, n_fft=2048, hop_length=_HOP))
    harmonic, percussive = librosa.decompose.hpss(stft, margin=(1.0, 3.0))
    percussive_ratio = float(percussive.sum() / (harmonic.sum() + percussive.sum() + 1e-9))
    if percussive_ratio > 0.6:
        return "drums"

    # Count how many pitch classes are simultaneously active on average.
    salience = _pitch_salience(audio)
    active = salience > (0.35 * salience.max(axis=0, keepdims=True) + 1e-9)
    voices = float(active.sum(axis=0).mean())
    return "poly" if voices > 1.6 else "mono"


# --------------------------------------------------------------------------- #
# monophonic
# --------------------------------------------------------------------------- #
def transcribe_monophonic(
    source: Audio | str | Path,
    fmin: float = 55.0,
    fmax: float = 1760.0,
    min_duration: float = 0.06,
    confidence_threshold: float = 0.5,
    pitch_tolerance: float = 0.6,
    max_gap: float = 0.25,
    auto_range: bool = True,
    name: str = "melody",
) -> Track:
    """Track a single voice with pYIN and segment it into notes.

    Args:
        source: Audio or path holding one dominant voice.
        fmin, fmax: Search range in Hz (default A1..A6).
        min_duration: Discard notes shorter than this (seconds).
        confidence_threshold: Minimum voicing probability to keep a frame.
        pitch_tolerance: How far, in semitones, the pitch may drift before a
            new note is started. Raise it for vibrato-heavy singing.
        max_gap: Bridge unvoiced dropouts shorter than this, in seconds, when
            the pitch either side agrees. Pitch trackers lose voicing in the
            middle of a held note surprisingly often; without this a single
            sustained note comes out as three or four stuttered ones.
        auto_range: Narrow ``fmin``/``fmax`` to the register the signal
            actually occupies before running pYIN. pYIN's cost scales with the
            width of its search, so this is typically a 3x speedup and it also
            keeps the tracker from locking onto partials far above the part.
            The narrowed range never widens past the arguments you passed.
        name: Name for the returned track.

    Returns:
        A monophonic track: no two notes overlap.
    """
    import librosa

    audio = source if isinstance(source, Audio) else load(source)
    if len(audio.samples) == 0:
        return Track(name=name)

    if auto_range:
        fmin, fmax = _occupied_range(audio, fmin, fmax)

    f0, voiced, voiced_prob = librosa.pyin(
        audio.samples,
        fmin=fmin,
        fmax=fmax,
        sr=audio.sample_rate,
        hop_length=_HOP,
        fill_na=np.nan,
    )
    times = librosa.frames_to_time(
        np.arange(len(f0)), sr=audio.sample_rate, hop_length=_HOP
    )
    rms = librosa.feature.rms(
        y=audio.samples, frame_length=2048, hop_length=_HOP
    )[0]
    rms = _match_length(rms, len(f0))

    pitches = np.full(len(f0), np.nan)
    usable = voiced & np.isfinite(f0) & (voiced_prob >= confidence_threshold)
    pitches[usable] = [hz_to_midi(f) for f in f0[usable]]

    frame_rate = audio.sample_rate / _HOP
    pitches = _bridge_dropouts(
        pitches, max_frames=int(round(max_gap * frame_rate)), tolerance=pitch_tolerance
    )

    # Onsets tell repeated notes apart from one held note, which the pitch
    # contour alone cannot: both look like an unbroken run at the same pitch.
    onsets = set(
        librosa.onset.onset_detect(
            y=audio.samples, sr=audio.sample_rate, hop_length=_HOP, backtrack=True
        ).tolist()
    )

    notes = _segment_pitch_track(
        pitches, times, rms, voiced_prob, pitch_tolerance, min_duration, onsets
    )
    return Track(name=name, notes=notes)


def _bridge_dropouts(
    pitches: np.ndarray, max_frames: int, tolerance: float
) -> np.ndarray:
    """Interpolate over short unvoiced gaps flanked by the same pitch."""
    if max_frames <= 0:
        return pitches

    filled = pitches.copy()
    voiced = np.flatnonzero(np.isfinite(pitches))
    for before, after in zip(voiced[:-1], voiced[1:]):
        gap = after - before - 1
        if 0 < gap <= max_frames and abs(pitches[after] - pitches[before]) <= tolerance:
            filled[before + 1 : after] = pitches[before]
    return filled


def _occupied_range(
    audio: Audio, fmin: float, fmax: float, floor: float = 0.10
) -> tuple[float, float]:
    """Tighten ``(fmin, fmax)`` to the register that actually carries energy.

    A cheap CQT shows which semitones are ever active; the search is then
    bounded to that span plus a few semitones of headroom, never widening
    beyond the caller's own limits.
    """
    from .notes import midi_to_hz

    cqt = _cqt(audio)
    per_bin = cqt.mean(axis=1)
    peak = per_bin.max()
    if peak <= 0:
        return fmin, fmax

    active = np.flatnonzero(per_bin >= floor * peak)
    if active.size == 0:
        return fmin, fmax

    import librosa

    base = librosa.note_to_midi(_FMIN_NOTE)
    low = midi_to_hz(base + int(active[0]) - 3)
    high = midi_to_hz(base + int(active[-1]) + 3)
    return max(fmin, low), min(fmax, high)


def _segment_pitch_track(
    pitches: np.ndarray,
    times: np.ndarray,
    rms: np.ndarray,
    confidence: np.ndarray,
    tolerance: float,
    min_duration: float,
    onsets: set[int] | None = None,
) -> list[Note]:
    """Group a frame-wise pitch contour into discrete notes.

    A new note starts when the pitch leaves ``tolerance`` of the current one,
    when voicing stops, or when ``onsets`` marks the frame - the last is what
    separates a repeated note from a single held one.
    """
    onsets = onsets or set()
    notes: list[Note] = []
    run_start: int | None = None
    run_pitches: list[float] = []

    def flush(end_index: int) -> None:
        if run_start is None or not run_pitches:
            return
        start, end = times[run_start], times[min(end_index, len(times) - 1)]
        if end - start < min_duration:
            return
        segment = slice(run_start, max(end_index, run_start + 1))
        notes.append(
            Note(
                start=float(start),
                end=float(end),
                pitch=int(round(float(np.median(run_pitches)))),
                velocity=_velocity_from_rms(rms[segment]),
                confidence=float(np.mean(confidence[segment])),
            )
        )

    for i, pitch in enumerate(pitches):
        if np.isnan(pitch):
            flush(i)
            run_start, run_pitches = None, []
            continue
        if run_start is None:
            run_start, run_pitches = i, [pitch]
            continue
        if i in onsets or abs(pitch - np.median(run_pitches)) > tolerance:
            flush(i)
            run_start, run_pitches = i, [pitch]
        else:
            run_pitches.append(pitch)
    flush(len(pitches) - 1)
    return notes


# --------------------------------------------------------------------------- #
# polyphonic
# --------------------------------------------------------------------------- #
def transcribe_polyphonic(
    source: Audio | str | Path,
    threshold: float = 0.30,
    min_duration: float = 0.07,
    max_gap: float = 0.05,
    max_polyphony: int = 8,
    subtract_scale: float = 1.0,
    backend: str = "auto",
    name: str = "keys",
) -> Track:
    """Detect overlapping notes (chords, piano, guitar, full mixes).

    Args:
        source: Audio or path.
        threshold: Activation threshold, 0..1 relative to the loudest frame.
            Lower it to catch quiet inner voices at the cost of false notes.
        min_duration: Minimum note length in seconds.
        max_gap: Bridge dropouts shorter than this within one pitch.
        max_polyphony: Most simultaneous notes to report per frame.
        subtract_scale: See :func:`_pitch_salience`. Lower it towards 0.8 if
            octave-doubled notes (the same pitch class played in two
            registers at once) are being missed.
        backend: ``"auto"``, ``"basic-pitch"`` or ``"cqt"``.
        name: Name for the returned track.

    Returns:
        A track whose notes may overlap in time.
    """
    audio = source if isinstance(source, Audio) else load(source)
    if len(audio.samples) == 0:
        return Track(name=name)

    if backend == "auto":
        backend = "basic-pitch" if _has_basic_pitch() else "cqt"

    if backend == "basic-pitch":  # pragma: no cover - optional heavy dep
        return _transcribe_basic_pitch(audio, threshold, min_duration, name)
    if backend != "cqt":
        raise ValueError(f"unknown backend {backend!r}")

    salience = _pitch_salience(
        audio, max_polyphony=max_polyphony, subtract_scale=subtract_scale
    )
    activation = salience >= threshold * (salience.max() + 1e-9)

    import librosa

    times = librosa.frames_to_time(
        np.arange(salience.shape[1]), sr=audio.sample_rate, hop_length=_HOP
    )
    midi_of_bin = librosa.note_to_midi(_FMIN_NOTE) + np.arange(salience.shape[0])

    notes = notes_from_activation(
        activation, salience, times, midi_of_bin, min_duration, max_gap
    )
    return Track(name=name, notes=notes)


#: Offsets (in semitones) and weights of the partials a pitched note excites.
#: 12 = octave, 19 = twelfth, 24 = double octave, and so on.
_PARTIALS = ((12, 0.55), (19, 0.40), (24, 0.30), (28, 0.25), (31, 0.20))


def _cqt(audio: Audio) -> np.ndarray:
    """Log-compressed CQT at one bin per semitone, C1..B7.

    The transform runs at three bins per semitone and then keeps the loudest
    of each triple, so slightly detuned or vibrato-heavy notes still land on
    their own semitone instead of smearing across two.
    """
    import librosa

    cqt = np.abs(
        librosa.cqt(
            audio.samples,
            sr=audio.sample_rate,
            hop_length=_HOP,
            fmin=librosa.note_to_hz(_FMIN_NOTE),
            n_bins=_N_BINS * 3,
            bins_per_octave=36,
        )
    )
    cqt = cqt.reshape(_N_BINS, 3, -1).max(axis=1)
    # Compress the dynamic range so soft notes survive next to loud ones.
    return np.log1p(10.0 * cqt)


def _harmonic_sum(cqt: np.ndarray) -> np.ndarray:
    """Score each pitch by its own energy plus that of its partials."""
    salience = cqt.copy()
    for offset, weight in _PARTIALS:
        salience[: _N_BINS - offset] += weight * cqt[offset:]
    return salience


def _pitch_salience(
    audio: Audio,
    max_polyphony: int = 8,
    threshold: float = 0.18,
    subtract_scale: float = 1.0,
) -> np.ndarray:
    """Estimate which pitches are sounding, as a ``(84, n_frames)`` map in 0..1.

    Harmonic summation alone cannot tell a real note from the partial of a
    lower one, so this runs iterative subtraction instead: take the strongest
    candidate in each frame, record it, subtract the partials it would have
    produced from the residual spectrum, and repeat. After a handful of passes
    only genuine fundamentals are left.

    Two guards keep the ghosts out. A candidate is only accepted if the CQT
    has real energy at its own fundamental, which rules out the subharmonic an
    octave below a loud note; and each accepted peak clears its immediate
    semitone neighbours, which removes the skirt of the CQT filter.

    Args:
        audio: Signal to analyse.
        max_polyphony: Most notes to pull out of any single frame.
        threshold: Stop accepting candidates below this fraction of the
            loudest salience in the file.
        subtract_scale: How much of a partial's predicted energy to remove.
            Below 1.0 an octave-doubled note keeps some residue and is more
            likely to be detected in its own right, at the cost of extra
            spurious notes.

    Returns:
        A non-negative array normalised so its maximum is 1.0.
    """
    cqt = _cqt(audio)
    n_frames = cqt.shape[1]
    frames = np.arange(n_frames)

    # A pitch needs audible energy at its own fundamental to be believable.
    present = (cqt / (cqt.max(axis=0, keepdims=True) + 1e-9)) > 0.12

    residual = cqt.copy()
    detected = np.zeros_like(cqt)
    ceiling = float((_harmonic_sum(cqt) * present).max())
    if ceiling <= 0:
        return detected

    for _ in range(max_polyphony):
        salience = _harmonic_sum(residual) * present
        best = salience.argmax(axis=0)
        strength = salience[best, frames]
        live = strength > threshold * ceiling
        if not live.any():
            break

        amplitude = residual[best, frames].copy()
        rows, cols = best[live], frames[live]
        detected[rows, cols] = np.maximum(detected[rows, cols], strength[live])

        # Remove this note's partials (and their filter skirts) from the residual.
        for offset, weight in _PARTIALS:
            for skirt, skirt_weight in ((0, 1.0), (-1, 0.6), (1, 0.6)):
                target = best + offset + skirt
                ok = live & (target >= 0) & (target < _N_BINS)
                r, c = target[ok], frames[ok]
                residual[r, c] -= np.minimum(
                    residual[r, c], subtract_scale * weight * skirt_weight * amplitude[ok]
                )

        # Consume the fundamental itself along with its neighbouring bins.
        for skirt in (-1, 0, 1):
            target = best + skirt
            ok = live & (target >= 0) & (target < _N_BINS)
            residual[target[ok], frames[ok]] = 0.0

        np.clip(residual, 0.0, None, out=residual)

    peak = detected.max()
    return detected / peak if peak > 0 else detected


def notes_from_activation(
    activation: np.ndarray,
    salience: np.ndarray,
    times: np.ndarray,
    midi_of_bin: np.ndarray,
    min_duration: float,
    max_gap: float,
) -> list[Note]:
    """Turn a boolean ``(pitch, frame)`` matrix into notes.

    Exposed separately so you can plug in activations from your own model and
    still reuse the segmentation, velocity estimation and MIDI export.
    """
    notes: list[Note] = []
    frame_gap = max(1, int(round(max_gap * len(times) / max(times[-1], 1e-9))))

    for row, active in enumerate(activation):
        pitch = int(midi_of_bin[row])
        for start, end in _runs(active, frame_gap):
            t0, t1 = float(times[start]), float(times[min(end, len(times) - 1)])
            if t1 - t0 < min_duration:
                continue
            strength = salience[row, start:end + 1]
            notes.append(
                Note(
                    start=t0,
                    end=t1,
                    pitch=pitch,
                    velocity=int(np.clip(40 + 87 * float(strength.max()), 1, 127)),
                    confidence=float(strength.mean()),
                )
            )
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def _runs(active: np.ndarray, max_gap_frames: int) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` index pairs of True runs, bridging gaps."""
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap_frames)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return list(zip(starts.tolist(), ends.tolist()))


def _has_basic_pitch() -> bool:
    try:  # pragma: no cover - depends on the machine
        import basic_pitch.inference  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _transcribe_basic_pitch(  # pragma: no cover - optional heavy dep
    audio: Audio, threshold: float, min_duration: float, name: str
) -> Track:
    """Run Spotify's basic-pitch model over the audio."""
    import tempfile

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
        audio.write(handle.name)
        _, _, note_events = predict(
            handle.name,
            ICASSP_2022_MODEL_PATH,
            onset_threshold=threshold,
            frame_threshold=threshold,
            minimum_note_length=min_duration * 1000,
        )

    notes = [
        Note(
            start=float(start),
            end=float(end),
            pitch=int(pitch),
            velocity=int(np.clip(amplitude * 127, 1, 127)),
            confidence=float(np.clip(amplitude, 0, 1)),
        )
        for start, end, pitch, amplitude, *_ in note_events
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return Track(name=name, notes=notes)


# --------------------------------------------------------------------------- #
# drums
# --------------------------------------------------------------------------- #
def transcribe_drums(
    source: Audio | str | Path,
    sensitivity: float = 1.0,
    hit_duration: float = 0.12,
    name: str = "drums",
) -> Track:
    """Detect percussive onsets and map them to General MIDI drum voices.

    Each onset is classified by where its energy sits: sub-bass -> kick,
    mid-band with broadband noise -> snare, high band -> hi-hat or cymbal
    depending on how long it rings.

    Args:
        source: Audio or path, ideally a drum stem.
        sensitivity: Scales the onset threshold; >1 detects more hits.
        hit_duration: Length given to each hit. Percussion is one-shot, so
            this only affects how the note looks in a piano roll.
        name: Name for the returned track.

    Returns:
        A track with ``is_drum`` set, ready for MIDI channel 10.
    """
    import librosa

    audio = source if isinstance(source, Audio) else load(source)
    if len(audio.samples) == 0:
        return Track(name=name, is_drum=True)

    onset_env = librosa.onset.onset_strength(
        y=audio.samples, sr=audio.sample_rate, hop_length=_HOP
    )
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=audio.sample_rate,
        hop_length=_HOP,
        backtrack=True,
        delta=0.15 / max(sensitivity, 1e-3),
    )
    times = librosa.frames_to_time(onsets, sr=audio.sample_rate, hop_length=_HOP)

    stft = np.abs(librosa.stft(audio.samples, n_fft=1024, hop_length=_HOP))
    freqs = librosa.fft_frequencies(sr=audio.sample_rate, n_fft=1024)
    bands = {
        "sub": freqs < 120,
        "low_mid": (freqs >= 120) & (freqs < 400),
        "mid": (freqs >= 400) & (freqs < 2000),
        "high": freqs >= 4000,
    }

    notes: list[Note] = []
    for frame, time in zip(onsets, times):
        window = stft[:, frame : frame + 6]
        if window.size == 0:
            continue

        total = float(window.sum()) + 1e-9
        share = {key: float(window[mask].sum()) / total for key, mask in bands.items()}
        ring = _decay_frames(stft[bands["high"], frame : frame + 40].sum(axis=0))
        voice = _classify_hit(share, ring)

        loudness = float(onset_env[min(frame, len(onset_env) - 1)])
        peak = float(onset_env.max()) + 1e-9
        notes.append(
            Note(
                start=float(time),
                end=float(time) + hit_duration,
                pitch=_DRUM_MAP[voice],
                velocity=int(np.clip(50 + 77 * loudness / peak, 1, 127)),
                confidence=float(np.clip(loudness / peak, 0, 1)),
            )
        )
    return Track(name=name, notes=notes, is_drum=True)


def _classify_hit(share: dict[str, float], ring: int) -> str:
    """Name a percussive hit from its band energy shares.

    Each voice gets a score rather than passing a fixed threshold, because the
    absolute share in any one band depends on how much else is playing at the
    same instant. Scoring and taking the best keeps a kick under a busy hi-hat
    pattern from being read as a hat just because the hat band is louder.
    """
    scores = {
        # A kick is almost all sub with nothing on top.
        "kick": 3.0 * share["sub"] - 0.5 * share["high"],
        # A snare is mid-heavy and broadband, but not sub-heavy.
        "snare": 2.0 * share["mid"] + 0.5 * share["low_mid"] - 1.5 * share["sub"],
        # Toms sit in the low-mids with little above.
        "tom": 2.5 * share["low_mid"] - 1.0 * share["high"] - 1.0 * share["sub"],
        # Cymbals and hats live up top; a long ring means a crash.
        "hat": 1.5 * share["high"] - 0.5 * share["sub"],
    }
    voice = max(scores, key=scores.__getitem__)
    if voice == "hat" and ring > 20:
        return "cymbal"
    return voice


def _decay_frames(envelope: np.ndarray, fraction: float = 0.25) -> int:
    """How many frames the envelope stays above ``fraction`` of its peak."""
    if envelope.size == 0:
        return 0
    return int(np.count_nonzero(envelope >= fraction * envelope.max()))


def _velocity_from_rms(rms: np.ndarray) -> int:
    if rms.size == 0:
        return 80
    db = 20 * np.log10(float(np.mean(rms)) + 1e-9)
    return int(np.clip(np.interp(db, [-60, -12], [30, 120]), 1, 127))


def _match_length(array: np.ndarray, length: int) -> np.ndarray:
    """Pad or trim ``array`` so it has exactly ``length`` entries."""
    if array.size == length:
        return array
    if array.size > length:
        return array[:length]
    return np.pad(array, (0, length - array.size), mode="edge")
