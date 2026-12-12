"""Local speech activity detection with Silero VAD."""

from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly
from silero_vad import get_speech_timestamps, load_silero_vad

from mondegrin.audio import SAMPLE_RATE
from mondegrin.records import SpeechActivity


class SileroVAD:
    """Detect speech in audio files using one locally loaded model."""

    def __init__(self):
        self._model = load_silero_vad()

    def detect(self, audio: Path) -> SpeechActivity:
        try:
            frames, rate = sf.read(audio, dtype="float32", always_2d=True)
        except (sf.LibsndfileError, OSError) as exc:
            raise ValueError(f"Cannot read audio: {audio} ({exc})") from exc
        if not len(frames):
            raise ValueError(f"Zero-duration recording: {audio}")

        mono = frames.mean(axis=1)
        if rate != SAMPLE_RATE:
            mono = resample_poly(mono, SAMPLE_RATE, rate)
        segments = get_speech_timestamps(
            mono,
            self._model,
            sampling_rate=SAMPLE_RATE,
            threshold=0.5,
            min_silence_duration_ms=100,
            min_speech_duration_ms=0,
            speech_pad_ms=0,
        )
        return SpeechActivity(
            total_samples=len(mono),
            intervals=[(segment["start"], segment["end"]) for segment in segments],
        )
