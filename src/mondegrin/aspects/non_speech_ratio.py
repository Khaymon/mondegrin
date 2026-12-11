from collections.abc import Iterable

import soundfile as sf
from pydantic import PrivateAttr

from ..analysis import Record
from .quantile import QuantileAspect


SAMPLE_RATE = 16000


def non_speech_fraction(total_samples: int, intervals: Iterable[tuple[int, int]]) -> float:
    """Return the fraction outside the union of half-open speech intervals."""
    covered_until = 0
    speech_samples = 0
    for start, end in sorted(intervals):
        end = min(end, total_samples)
        speech_samples += max(0, end - max(covered_until, start))
        covered_until = max(covered_until, end)
    return (total_samples - speech_samples) / total_samples


def _load_ratio_estimator():
    try:
        from scipy.signal import resample_poly
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ModuleNotFoundError as exc:
        raise ValueError(
            "The non_speech_ratio aspect requires the vad extra. "
            "Install it with 'uv sync --extra vad' or run 'uv run --extra vad mondegrin analyze ...'."
        ) from exc
    model = load_silero_vad()

    def estimate(mono, rate: int) -> float:
        if rate != SAMPLE_RATE:
            mono = resample_poly(mono, SAMPLE_RATE, rate)
        segments = get_speech_timestamps(
            mono, model, sampling_rate=SAMPLE_RATE, threshold=0.5,
            min_silence_duration_ms=100, min_speech_duration_ms=0, speech_pad_ms=0,
        )
        return non_speech_fraction(len(mono), ((s["start"], s["end"]) for s in segments))

    return estimate


class NonSpeechRatio(QuantileAspect):
    title = "Non-speech ratio"
    description = (
        "Fraction of the recording outside detected speech (0 to 1), including audio "
        "before the first speech interval and after the last."
    )
    _estimate = PrivateAttr(default_factory=_load_ratio_estimator)

    def measure(self, record: Record) -> float:
        try:
            frames, rate = sf.read(record.audio, dtype="float32", always_2d=True)
        except (sf.LibsndfileError, OSError) as exc:
            raise ValueError(f"Cannot read audio: {record.audio} (line {record.line}): {exc}") from exc
        if not len(frames):
            raise ValueError(f"Zero-duration recording: {record.audio} (line {record.line})")

        return self._estimate(frames.mean(axis=1), rate)
