"""
EEG Feature Extraction Module

Extracts time-domain and frequency-domain features from
windowed EEG data for classical ML classifiers.
"""

import numpy as np
from scipy import stats
from scipy.fft import rfft, rfftfreq
from typing import List, Dict

from src.preprocessing import SAMPLING_RATE, CHANNEL_NAMES, OCCIPITAL_INDICES


def zero_crossing_rate(signal: np.ndarray) -> float:
    """Calculate the zero-crossing rate of a signal."""
    return np.sum(np.abs(np.diff(np.sign(signal))) > 0) / len(signal)


def compute_band_power(
    fft_magnitude: np.ndarray,
    freqs: np.ndarray,
    low: float,
    high: float
) -> float:
    """Compute power in a specific frequency band."""
    band_mask = (freqs >= low) & (freqs <= high)
    if not np.any(band_mask):
        return 0.0
    return np.sum(fft_magnitude[band_mask] ** 2)


def extract_time_features(window: np.ndarray) -> List[float]:
    """
    Extract time-domain features from a single window.

    Args:
        window: (window_size, n_channels)

    Returns:
        Flat list of features across all channels
    """
    features = []
    for ch in range(window.shape[1]):
        signal = window[:, ch]
        features.extend([
            np.mean(signal),
            np.std(signal),
            np.min(signal),
            np.max(signal),
            float(stats.kurtosis(signal)),
            float(stats.skew(signal)),
            zero_crossing_rate(signal),
        ])
    return features


def extract_frequency_features(
    window: np.ndarray,
    fs: int = SAMPLING_RATE
) -> List[float]:
    """
    Extract frequency-domain features from a single window.

    Args:
        window: (window_size, n_channels)
        fs: sampling frequency

    Returns:
        Flat list of frequency features across all channels
    """
    features = []
    freqs = rfftfreq(window.shape[0], d=1.0 / fs)

    for ch in range(window.shape[1]):
        signal = window[:, ch]
        fft_mag = np.abs(rfft(signal))

        theta_power = compute_band_power(fft_mag, freqs, 4.0, 8.0)
        alpha_power = compute_band_power(fft_mag, freqs, 8.0, 13.0)
        beta_power = compute_band_power(fft_mag, freqs, 13.0, 30.0)
        total_power = np.sum(fft_mag ** 2)
        dominant_freq = freqs[np.argmax(fft_mag[1:])+1] if len(fft_mag) > 1 else 0.0

        features.extend([
            theta_power,
            alpha_power,
            beta_power,
            total_power,
            dominant_freq,
        ])
    return features


def extract_all_features(windows: np.ndarray) -> np.ndarray:
    """
    Extract all features from an array of windows.

    Args:
        windows: (n_windows, window_size, n_channels)

    Returns:
        feature_matrix: (n_windows, n_features)
    """
    all_features = []
    for i in range(windows.shape[0]):
        window = windows[i]
        time_feats = extract_time_features(window)
        freq_feats = extract_frequency_features(window)
        all_features.append(time_feats + freq_feats)

    return np.array(all_features)


def get_feature_names() -> List[str]:
    """Return human-readable names for all extracted features."""
    names = []
    time_feat_names = ['mean', 'std', 'min', 'max', 'kurtosis', 'skewness', 'zcr']
    freq_feat_names = ['theta_power', 'alpha_power', 'beta_power', 'total_power', 'dominant_freq']

    for ch in CHANNEL_NAMES:
        for feat in time_feat_names:
            names.append(f"{ch}_{feat}")
    for ch in CHANNEL_NAMES:
        for feat in freq_feat_names:
            names.append(f"{ch}_{feat}")

    return names
