"""Voiceover with Piper (offline neural TTS), fitted to the Reel's timeline.

The animation has a fixed timeline, so each narration line gets a slot
(start, latest end). A line that runs long is re-spoken slightly faster
(down to MIN_SCALE); the script is written short enough that this is rare.

Voice model: en_US-ryan-high (the same voice as the Lakers channel). It is
~115 MB, so it is not in the repo: download both files from
https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/ryan/high
into assets/voices/.
"""
from __future__ import annotations

import io
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.sfx import SR

VOICE_PATH = Path(__file__).resolve().parent.parent / "assets" / "voices" / "en_US-ryan-high.onnx"
SPEED = 0.92       # Piper length_scale: < 1 speaks faster
MIN_SCALE = 0.78   # never faster than this; it starts to sound rushed

# English TTS mangles some names. Spell them the way they are said.
PRONOUNCE = {
    "Jokić": "Yokich",
    "Antetokounmpo": "Antetokoonmpo",
    "SGA": "S G A",
    "Gilgeous-Alexander": "Gilgeous Alexander",
}


def speakable(text: str) -> str:
    """Prepare on-screen text for the TTS: names, then accents to sounds."""
    for written, said in PRONOUNCE.items():
        text = text.replace(written, said)
    # Slavic letters to their English sounds before stripping accents:
    # "Dončić" -> "Donchich", not "Doncic" (which TTS reads as "don-sick")
    for a, b in (("č", "ch"), ("ć", "ch"), ("š", "sh"), ("ž", "zh"), ("đ", "j"),
                 ("Č", "Ch"), ("Ć", "Ch"), ("Š", "Sh"), ("Ž", "Zh")):
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


@dataclass
class Line:
    text: str          # what is said (on-screen spelling; converted for TTS)
    start: float       # seconds into the Reel
    end: float         # must be finished by this time
    audio: np.ndarray | None = None

    @property
    def spoken_end(self) -> float:
        return self.start + len(self.audio) / SR


class Narrator:
    def __init__(self, voice_path: Path = VOICE_PATH):
        if not voice_path.exists():
            raise FileNotFoundError(
                f"Piper voice not found at {voice_path}. Download en_US-ryan-high.onnx and "
                ".onnx.json from https://huggingface.co/rhasspy/piper-voices into assets/voices/")
        from piper import PiperVoice, SynthesisConfig
        self._config = SynthesisConfig
        self.voice = PiperVoice.load(str(voice_path))

    def _speak(self, text: str, scale: float) -> np.ndarray:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            self.voice.synthesize_wav(speakable(text), w,
                                      syn_config=self._config(length_scale=scale))
        buf.seek(0)
        with wave.open(buf) as r:
            rate = r.getframerate()
            pcm = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16) / 32768
        # Piper speaks at 22.05 kHz mono; resample to the Reel's 48 kHz
        n_out = int(len(pcm) * SR / rate)
        audio = np.interp(np.linspace(0, len(pcm) - 1, n_out), np.arange(len(pcm)), pcm)
        # trim the model's leading/trailing silence so lines start on cue
        loud = np.flatnonzero(np.abs(audio) > 0.01)
        if len(loud):
            audio = audio[max(0, loud[0] - 480): loud[-1] + 2400]
        return audio

    def fit(self, lines: list[Line]) -> list[Line]:
        """Synthesise every line, speeding up any that overrun their slot."""
        for line in lines:
            slot = line.end - line.start
            scale = SPEED
            audio = self._speak(line.text, scale)
            while len(audio) / SR > slot and scale > MIN_SCALE:
                scale = max(MIN_SCALE, scale * slot / (len(audio) / SR) * 0.98)
                audio = self._speak(line.text, scale)
            if len(audio) / SR > slot:
                print(f"  note: line runs {len(audio) / SR - slot:.1f}s past its slot: {line.text!r}")
            line.audio = audio
        return lines


def mix_voice(track, lines: list[Line], gain: float = 0.9):
    """Put the narration on the track, centred, after ducking what is there."""
    track.duck([(l.start, l.spoken_end) for l in lines], depth=0.3)
    for line in lines:
        track.add(line.audio, line.start, gain, pan=0.0)
