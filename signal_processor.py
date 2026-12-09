"""Offline ECG processing for variant 2; no dependencies on the HTTP layer."""

import math

import numpy as np
from scipy import signal
from wfdb.processing import gqrs_detect

from config import (
    DEFAULT_FS,
    DETECTOR_START_PADDING_SECONDS,
    DETECTOR_END_PADDING_SECONDS,
    DETECTOR_SCALE_QUANTILE,
    FLATLINE_EPS,
    FILTER_ORDER,
    HIGH_CUTOFF_HZ,
    LOW_CUTOFF_HZ,
    MAX_FS,
    MAX_ABS_SAMPLE,
    MAX_SAMPLES,
    MIN_SIGNAL_SECONDS,
    REFRACTORY_SECONDS,
    R_SEARCH_SECONDS,
)


def _validate(raw_data: np.ndarray, fs: float) -> np.ndarray:
    if not math.isfinite(fs) or not 2 * HIGH_CUTOFF_HZ < fs <= MAX_FS:
        raise ValueError(f"fs must be greater than {2 * HIGH_CUTOFF_HZ:g} and at most {MAX_FS:g} Hz")
    data = np.asarray(raw_data, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("A single ECG channel is required")
    if not math.ceil(MIN_SIGNAL_SECONDS * fs) <= data.size <= MAX_SAMPLES:
        raise ValueError(f"Signal must contain at least {MIN_SIGNAL_SECONDS:g} seconds and at most {MAX_SAMPLES} samples")
    if not np.all(np.isfinite(data)):
        raise ValueError("Signal contains NaN or infinite values")
    if np.max(np.abs(data)) > MAX_ABS_SAMPLE:
        raise ValueError("Signal amplitude exceeds the supported numerical range")
    return data


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    low_cutoff = float(kwargs.get("low_cutoff_hz", LOW_CUTOFF_HZ))
    high_cutoff = float(kwargs.get("high_cutoff_hz", HIGH_CUTOFF_HZ))
    order = int(kwargs.get("filter_order", FILTER_ORDER))
    data = _validate(raw_data, fs)
    if not (math.isfinite(low_cutoff) and math.isfinite(high_cutoff)) or not 0 < low_cutoff < high_cutoff < fs / 2:
        raise ValueError("Filter cutoffs must satisfy 0 < low_cutoff_hz < high_cutoff_hz < fs / 2")
    if order < 1:
        raise ValueError("filter_order must be a positive integer")
    sos = signal.butter(
        order, (low_cutoff, high_cutoff),
        btype="bandpass", fs=fs, output="sos",
    )
    return signal.sosfiltfilt(sos, data)


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list[float]:
    """Return R-peak timestamps in seconds, measured from the first sample."""
    r_search_s = float(kwargs.get("r_search_seconds", R_SEARCH_SECONDS))
    refractory_s = float(kwargs.get("refractory_seconds", REFRACTORY_SECONDS))
    if not (math.isfinite(r_search_s) and r_search_s > 0 and math.isfinite(refractory_s) and refractory_s > 0):
        raise ValueError("r_search_seconds and refractory_seconds must be positive finite numbers")
    data = _validate(filtered_data, fs)
    centered = data - np.median(data)
    scale = float(np.quantile(np.abs(centered), DETECTOR_SCALE_QUANTILE))
    if np.ptp(data) <= FLATLINE_EPS or scale <= FLATLINE_EPS:
        return []

    # GQRS works in physical amplitude units; normalize only its input. Locate
    # the final R extremum in the actual filtered waveform using a consistent
    # dominant QRS polarity across the recording to avoid R/S flipping on
    # biphasic complexes.
    pre = round(DETECTOR_START_PADDING_SECONDS * fs)
    post = round(DETECTOR_END_PADDING_SECONDS * fs)
    normalized = centered / scale
    extended = np.pad(normalized, (0, post), mode="reflect")
    extended = np.pad(extended, (pre, 0), mode="edge")
    candidates = gqrs_detect(sig=extended, fs=fs) - pre
    candidates = candidates[(candidates >= 0) & (candidates < data.size)]
    if candidates.size == 0:
        return []

    radius = max(1, round(r_search_s * fs))
    refractory = max(1, round(refractory_s * fs))

    pos_extrema = []
    neg_extrema = []
    for candidate in candidates:
        left = max(0, int(candidate) - radius)
        right = min(data.size, int(candidate) + radius + 1)
        if right <= left:
            continue
        seg = centered[left:right]
        pos_extrema.append(float(np.max(seg)))
        neg_extrema.append(float(np.max(-seg)))
    polarity = 1.0 if np.median(pos_extrema) >= np.median(neg_extrema) else -1.0

    peaks = []
    for candidate in candidates:
        left = max(0, int(candidate) - radius)
        right = min(data.size, int(candidate) + radius + 1)
        if right <= left:
            continue
        segment = polarity * centered[left:right]
        peak = left + int(np.argmax(segment))
        if peaks and peak - peaks[-1] < refractory:
            if polarity * centered[peak] > polarity * centered[peaks[-1]]:
                peaks[-1] = peak
        else:
            peaks.append(peak)
    return [float(index / fs) for index in peaks]


def extract_features(filtered_data: np.ndarray, detected_events: list[float], fs: float) -> dict:
    """Compute time-domain RR variability. Insufficient data produce JSON null."""
    data = _validate(filtered_data, fs)
    peaks = np.asarray(detected_events, dtype=np.float64)
    if peaks.ndim != 1 or not np.all(np.isfinite(peaks)):
        raise ValueError("R-peak times must be a finite one-dimensional sequence")
    if peaks.size and (peaks[0] < 0 or peaks[-1] >= data.size / fs or np.any(np.diff(peaks) <= 0)):
        raise ValueError("R-peak times must be strictly increasing and within the recording")
    rr = np.diff(peaks) * 1000.0
    sdnn = float(np.std(rr, ddof=1)) if rr.size >= 2 else None
    rmssd = float(np.sqrt(np.mean(np.square(np.diff(rr))))) if rr.size >= 2 else None
    return {
        "sdnn_ms": sdnn,
        "rmssd_ms": rmssd,
        "r_peak_count": int(peaks.size),
        "rr_interval_count": int(rr.size),
        "mean_amplitude": float(np.mean(data)),
        "std_amplitude": float(np.std(data)),
    }


def process_biosignal(raw_signal_list: list[float], fs: float = DEFAULT_FS) -> dict:
    raw = _validate(np.asarray(raw_signal_list, dtype=np.float64), fs)
    filtered = filter_signal(raw, fs)
    events = detect_events(filtered, fs)
    return {
        "raw_signal": raw.tolist(),
        "filtered_signal": filtered.tolist(),
        "detected_events": events,
        "calculated_features": extract_features(filtered, events, fs),
    }
