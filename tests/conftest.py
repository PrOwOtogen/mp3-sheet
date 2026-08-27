"""Synthetic audio fixtures.

Tests run on generated tones rather than real recordings: the ground truth is
then exact, so a detector regression shows up as a wrong note name instead of a
judgement call.
"""

from __future__ import annotations

import numpy as np
import pytest

from mp3sheet.audio import Audio
from mp3sheet.notes import midi_to_hz

SR = 22050


def tone(pitch: int, duration: float, amplitude: float = 0.4) -> np.ndarray:
    """One note with a couple of partials and a short fade in/out."""
    t = np.arange(int(SR * duration)) / SR
    envelope = np.minimum(1.0, np.minimum(t * 50, (duration - t) * 50))
    freq = midi_to_hz(pitch)
    wave = (
        np.sin(2 * np.pi * freq * t)
        + 0.4 * np.sin(4 * np.pi * freq * t)
        + 0.2 * np.sin(6 * np.pi * freq * t)
    )
    return amplitude * envelope * wave


def sequence(pitches: list[int], duration: float = 0.35) -> Audio:
    """A monophonic run of notes, one after another."""
    return Audio(np.concatenate([tone(p, duration) for p in pitches]).astype(np.float32), SR)


def chords(shapes: list[list[int]], duration: float = 0.6) -> Audio:
    """A sequence of block chords."""
    blocks = [
        sum(tone(p, duration, 0.25) for p in shape) for shape in shapes
    ]
    return Audio(np.concatenate(blocks).astype(np.float32), SR)


@pytest.fixture
def scale() -> Audio:
    """C major scale, C4 up to C5."""
    return sequence([60, 62, 64, 65, 67, 69, 71, 72])


@pytest.fixture
def progression() -> Audio:
    """C - Dm - G - C in root position."""
    return chords([[60, 64, 67], [62, 65, 69], [55, 59, 62], [60, 64, 67]])


@pytest.fixture
def beat_loop() -> Audio:
    """Four bars of noise bursts on a steady 120 BPM eighth-note grid."""
    rng = np.random.default_rng(0)
    samples = np.zeros(int(SR * 8.0), dtype=np.float32)
    step = 0.25  # eighths at 120 BPM

    hat_length = int(0.04 * SR)
    hat_decay = np.exp(-np.arange(hat_length) / 200)
    kick_length = int(0.12 * SR)
    kick_decay = np.exp(-np.arange(kick_length) / 900)
    # A real kick is a low sine sweep with only a faint click of noise on top.
    kick_t = np.arange(kick_length) / SR
    kick = (
        0.9 * np.sin(2 * np.pi * 55 * kick_t) * kick_decay
        + 0.05 * rng.standard_normal(kick_length) * np.exp(-np.arange(kick_length) / 60)
    ).astype(np.float32)

    for index in range(32):
        start = int(index * step * SR)
        if index % 4 == 0:
            samples[start : start + kick_length] += kick
        else:
            burst = (0.35 * rng.standard_normal(hat_length) * hat_decay).astype(np.float32)
            samples[start : start + hat_length] += burst
    return Audio(samples, SR)
