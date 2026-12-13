"""Local speech activity detection with Silero VAD."""

from importlib.metadata import version
from typing import ClassVar

from pydantic import BaseModel, computed_field
from pydantic_settings import SettingsConfigDict
from silero_vad import get_speech_timestamps_sequence, load_silero_vad

from mondegrin.audio import MONO_16K, AudioFormat
from mondegrin.models.base import AudioModel, AudioModelInput, ModelSettings, Resource
from mondegrin.records import SpeechActivity


class SileroVADSettings(ModelSettings):
    model_config = SettingsConfigDict(env_prefix="MONDEGRIN_VAD_")

    @computed_field
    @property
    def silero_version(self) -> str:
        return version("silero-vad")


class SileroVADOutput(BaseModel):
    speech_activity: SpeechActivity


class SileroVAD(AudioModel[SileroVADOutput]):
    """Detect speech in audio files using one locally loaded model."""

    version: ClassVar[str] = "1"
    audio_format: ClassVar[AudioFormat] = MONO_16K
    device = Resource.CPU

    def __init__(self, settings: SileroVADSettings | None = None):
        self.settings = settings or SileroVADSettings()
        self._model = load_silero_vad(sequence=True)

    def run(self, inputs: AudioModelInput) -> SileroVADOutput:
        samples = inputs.samples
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
        return SileroVADOutput(speech_activity=activity)
