"""Sound effects synthesised in code, so there is nothing to license.

Everything is plain numpy at 48 kHz stereo. Each effect is a short buffer
placed at an exact time on the Reel's timeline, so the sound lands on the
same frame as the thing it belongs to.

    track = Track(duration)
    track.add(ping(1900), at=1.23, gain=0.3, pan=-0.6)
    track.write("out.wav")
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48_000
RNG = np.random.default_rng(7)  # fixed seed: the same Reel always sounds the same


# =============================================================================
# Building blocks
# =============================================================================
def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    """Fast linear attack, exponential decay (seconds)."""
    t = np.arange(n) / SR
    env = np.exp(-t / decay)
    a = max(1, int(attack * SR))
    env[:a] *= np.linspace(0, 1, a)
    return env


def band_noise(dur: float, lo: float, hi: float) -> np.ndarray:
    """White noise kept only between lo and hi Hz (done in the frequency domain)."""
    n = int(dur * SR)
    spec = np.fft.rfft(RNG.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    out = np.fft.irfft(spec, n)
    return out / (np.abs(out).max() + 1e-9)


# =============================================================================
# The effects
# =============================================================================
def ping(freq: float, dur: float = 0.09) -> np.ndarray:
    """A made shot: bright, short, a touch of 'net' noise on top."""
    t = _t(dur)
    tone = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * freq * 2.01 * t)
    out = tone * _env(len(t), 0.002, 0.025) + 0.25 * band_noise(dur, 4000, 9000) * _env(len(t), 0.001, 0.012)
    return out / np.abs(out).max()


def tok(freq: float, dur: float = 0.06) -> np.ndarray:
    """A missed shot: muted and wooden, no shine."""
    t = _t(dur)
    out = np.sin(2 * np.pi * freq * t) * _env(len(t), 0.001, 0.014)
    out += 0.35 * band_noise(dur, 300, 1500) * _env(len(t), 0.001, 0.008)
    return out / np.abs(out).max()


def whoomp(dur: float = 0.8) -> np.ndarray:
    """Soft low swell for the headline: a sine sweeping 90 -> 50 Hz."""
    t = _t(dur)
    f = np.linspace(90, 50, len(t))
    out = np.sin(2 * np.pi * np.cumsum(f) / SR)
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    return out * env


def whoosh(dur: float = 1.3) -> np.ndarray:
    """Rising air: noise bands that brighten over time, swelling then cut."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    bands = [(150, 500), (400, 1200), (1000, 2500), (2000, 5000), (4000, 9000)]
    for i, (lo, hi) in enumerate(bands):
        centre = (i + 0.5) / len(bands) * dur
        out += band_noise(dur, lo, hi) * np.exp(-((t - centre) / (dur / 4)) ** 2)
    env = np.clip(t / (dur * 0.85), 0, 1) ** 2 * np.clip((dur - t) / 0.08, 0, 1)
    return out * env / (np.abs(out).max() + 1e-9)


def impact(dur: float = 0.7, pitch: float = 1.0) -> np.ndarray:
    """A soft hit: low thump with a falling pitch plus a short bright transient."""
    t = _t(dur)
    f = 110 * pitch * np.exp(-t / 0.08) + 45 * pitch
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(len(t), 0.003, 0.18)
    click = band_noise(dur, 2000, 7000) * _env(len(t), 0.001, 0.015) * 0.4
    tone = np.sin(2 * np.pi * 660 * pitch * t) * _env(len(t), 0.002, 0.12) * 0.25
    out = body + click + tone
    return out / np.abs(out).max()


def swell(dur: float = 1.6, root: float = 220.0) -> np.ndarray:
    """A quiet major chord that fades in and out: colour arriving."""
    t = _t(dur)
    out = sum(np.sin(2 * np.pi * root * r * t) for r in (1, 1.26, 1.5, 2))
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    return out * env / 4


def tick(freq: float = 2400, dur: float = 0.03) -> np.ndarray:
    """A tiny counter tick for numbers counting up."""
    t = _t(dur)
    return np.sin(2 * np.pi * freq * t) * _env(len(t), 0.0005, 0.006)


# =============================================================================
# Mixing
# =============================================================================
class Track:
    """A stereo timeline. Add mono buffers at times, with gain and pan."""

    def __init__(self, duration: float):
        self.buf = np.zeros((int(duration * SR) + SR, 2))
        self.duration = duration

    def add(self, sound: np.ndarray, at: float, gain: float = 1.0, pan: float = 0.0):
        """pan: -1 = hard left, 0 = centre, +1 = hard right (constant-power)."""
        start = int(at * SR)
        if start >= len(self.buf) or start < 0:
            return
        end = min(len(self.buf), start + len(sound))
        angle = (pan + 1) * np.pi / 4
        s = sound[: end - start] * gain
        self.buf[start:end, 0] += s * np.cos(angle)
        self.buf[start:end, 1] += s * np.sin(angle)

    def add_stereo(self, stereo: np.ndarray, at: float, gain: float = 1.0):
        start = int(at * SR)
        end = min(len(self.buf), start + len(stereo))
        self.buf[start:end] += stereo[: end - start] * gain

    def duck(self, spans: list[tuple[float, float]], depth: float = 0.35, fade: float = 0.12):
        """Lower everything already on the track during (start, end) spans.

        Used to tuck the effects under the voiceover so words stay clear.
        """
        t = np.arange(len(self.buf)) / SR
        gain = np.ones(len(t))
        for a, b in spans:
            ramp_in = np.clip((t - (a - fade)) / fade, 0, 1)
            ramp_out = np.clip(((b + fade) - t) / fade, 0, 1)
            gain = np.minimum(gain, 1 - (1 - depth) * np.minimum(ramp_in, ramp_out))
        self.buf *= gain[:, None]

    def master(self, peak_db: float = -1.0) -> np.ndarray:
        """Soft-limit (tanh) and normalise to a peak level. Returns int16 stereo."""
        out = self.buf[: int(self.duration * SR)]
        out = np.tanh(out * 1.2)
        out *= 10 ** (peak_db / 20) / (np.abs(out).max() + 1e-9)
        return (out * 32767).astype(np.int16)

    def write(self, path: Path, peak_db: float = -1.0) -> Path:
        data = self.master(peak_db)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(data.tobytes())
        return path


def shot_rain(track: Track, times: np.ndarray, made: np.ndarray, visible: np.ndarray,
              pan: float = 0.0, gain: float = 0.5):
    """One sound per shot. Gain falls as shots crowd together, so the end of
    the rain is a dense patter rather than a wall of noise."""
    order = np.argsort(times)
    times, made, visible = times[order], made[order], visible[order]
    for i, (t, m, v) in enumerate(zip(times, made, visible)):
        if not v:
            continue
        # shots within +/-0.1 s of this one
        crowd = np.searchsorted(times, t + 0.1) - np.searchsorted(times, t - 0.1)
        g = gain / np.sqrt(max(crowd, 1))
        jitter = RNG.uniform(0.92, 1.08)
        snd = ping(1900 * jitter) if m else tok(560 * jitter)
        # a little stereo spread around the side's pan
        track.add(snd, t, g * (1.0 if m else 0.7), np.clip(pan + RNG.uniform(-0.15, 0.15), -1, 1))


def count_ticks(track: Track, start: float, dur: float, n: int, gain: float = 0.25):
    """n ticks spread over a count-up that eases in and out (matches `phase`)."""
    if n <= 0:
        return
    # invert smoothstep numerically: tick when the shown value passes each step
    xs = np.linspace(0, 1, 2000)
    ys = xs * xs * (3 - 2 * xs)
    for k in range(1, n + 1):
        x = xs[np.searchsorted(ys, k / n)] if k < n else 1.0
        track.add(tick(2200 + 40 * k), start + x * dur, gain)
