"""Local speech activity detection with Silero VAD."""

from importlib.metadata import version
from typing import ClassVar

from pydantic_settings import BaseSettings, SettingsConfigDict
from silero_vad import get_speech_timestamps_sequence, load_silero_vad

from mondegrin.audio import MONO_16K, AudioFormat
from mondegrin.models.base import AudioModel, AudioModelInput, Resource
from mondegrin.records import SpeechActivity


class SileroVADSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_VAD_")


class SileroVAD(AudioModel):
    """Detect speech in audio files using one locally loaded model."""

    version: ClassVar[str] = "1"
    audio_format: ClassVar[AudioFormat] = MONO_16K
    device = Resource.CPU
    fields: ClassVar[frozenset[str]] = frozenset({"speech_activity"})

    def __init__(self, settings: SileroVADSettings | None = None):
        settings = settings or SileroVADSettings()
        self.settings = {
            **settings.model_dump(mode="json"),
            "silero_vad_version": version("silero-vad"),
        }
        self._model = load_silero_vad(sequence=True)

    def annotate(self, inputs: AudioModelInput) -> dict[str, object]:
        samples = inputs.samples_for(self.audio_format)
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
