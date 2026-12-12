"""Local speech activity detection with Silero VAD."""

import numpy as np
from silero_vad import get_speech_timestamps_sequence, load_silero_vad

from mondegrin.audio import MONO_16K
from mondegrin.models.base import AudioModel, Resource
from mondegrin.records import SpeechActivity


class SileroVAD(AudioModel):
    """Detect speech in audio files using one locally loaded model."""

    input_format = MONO_16K
    resource = Resource.CPU
    fields = frozenset({"speech_activity"})

    def __init__(self):
        self._model = load_silero_vad(sequence=True)

    def annotate(self, samples: np.ndarray) -> dict[str, object]:
        segments = get_speech_timestamps_sequence(
            samples,
            self._model,
            sampling_rate=MONO_16K.rate,
            threshold=0.5,
            min_silence_duration_ms=100,
            min_speech_duration_ms=0,
            speech_pad_ms=0,
        )
        activity = SpeechActivity(
            total_samples=len(samples),
            intervals=[(segment["start"], segment["end"]) for segment in segments],
        )
        return {"speech_activity": activity}
