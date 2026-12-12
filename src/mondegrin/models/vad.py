"""Local speech activity detection with Silero VAD."""

from pathlib import Path

import numpy as np
from silero_vad import get_speech_timestamps, load_silero_vad

from mondegrin.audio import MONO_16K, SAMPLE_RATE, prepare_audio
from mondegrin.models.base import AudioModel
from mondegrin.records import SpeechActivity


class SileroVAD(AudioModel):
    """Detect speech in audio files using one locally loaded model."""

    input_format = MONO_16K
    resource = "cpu"
    fields = frozenset({"speech_activity"})

    def __init__(self):
        self._model = load_silero_vad()

    def annotate(self, samples: np.ndarray) -> dict[str, object]:
        return {"speech_activity": self.detect_samples(samples)}

    def detect(self, audio: Path) -> SpeechActivity:
        return self.detect_samples(prepare_audio(audio, [MONO_16K])[MONO_16K])

    def detect_samples(self, samples: np.ndarray) -> SpeechActivity:
        segments = get_speech_timestamps(
            samples.copy(),  # Silero converts this buffer to a writable Torch tensor.
            self._model,
            sampling_rate=SAMPLE_RATE,
            threshold=0.5,
            min_silence_duration_ms=100,
            min_speech_duration_ms=0,
            speech_pad_ms=0,
        )
        return SpeechActivity(
            total_samples=len(samples),
            intervals=[(segment["start"], segment["end"]) for segment in segments],
        )
