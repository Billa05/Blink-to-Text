"""
EEG Signal Preprocessing Module

Handles bandpass filtering, notch filtering, normalization,
and sliding window segmentation of raw EEG data.
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional


# Emotiv EPOC channel names in dataset order
CHANNEL_NAMES = [
    'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
    'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
]

# Occipital channels most relevant for eye state detection
OCCIPITAL_CHANNELS = ['O1', 'O2']
OCCIPITAL_INDICES = [CHANNEL_NAMES.index(ch) for ch in OCCIPITAL_CHANNELS]

SAMPLING_RATE = 128  # Hz


def bandpass_filter(
    data: np.ndarray,
    lowcut: float = 1.0,
    highcut: float = 50.0,
    fs: int = SAMPLING_RATE,
    order: int = 4
) -> np.ndarray:
    """Apply a Butterworth bandpass filter to remove DC offset and high-freq noise."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    filtered = np.zeros_like(data)
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered


def notch_filter(
    data: np.ndarray,
    freq: float = 50.0,
    fs: int = SAMPLING_RATE,
    quality: float = 30.0
) -> np.ndarray:
    """Apply a notch filter to remove powerline interference."""
    b, a = iirnotch(freq, quality, fs)
    filtered = np.zeros_like(data)
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered


def normalize(data: np.ndarray, scaler: Optional[StandardScaler] = None) -> Tuple[np.ndarray, StandardScaler]:
    """Normalize each channel to zero mean and unit variance."""
    if scaler is None:
        scaler = StandardScaler()
        normalized = scaler.fit_transform(data)
    else:
        normalized = scaler.transform(data)
    return normalized, scaler


def create_sliding_windows(
    data: np.ndarray,
    labels: np.ndarray,
    window_size: int = 32,
    overlap: float = 0.75
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment data into sliding windows.

    Args:
        data: (n_samples, n_channels)
        labels: (n_samples,) binary labels
        window_size: number of samples per window (128 = 1 second at 128 Hz)
        overlap: fraction of overlap between consecutive windows

    Returns:
        windows: (n_windows, window_size, n_channels)
        window_labels: (n_windows,) majority-vote label per window
    """
    step = int(window_size * (1 - overlap))
    n_windows = (len(data) - window_size) // step + 1

    windows = np.zeros((n_windows, window_size, data.shape[1]))
    window_labels = np.zeros(n_windows)

    for i in range(n_windows):
        start = i * step
        end = start + window_size
        windows[i] = data[start:end]
        # Majority vote for window label
        window_labels[i] = 1.0 if np.mean(labels[start:end]) >= 0.5 else 0.0

    return windows, window_labels


def preprocess_pipeline(
    X: pd.DataFrame,
    y: pd.DataFrame,
    lowcut: float = 1.0,
    highcut: float = 50.0,
    notch_freq: float = 50.0,
    window_size: int = 32,
    overlap: float = 0.75,
    scaler: Optional[StandardScaler] = None
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Full preprocessing pipeline: filter → normalize → window.

    Returns:
        windows: (n_windows, window_size, n_channels)
        labels: (n_windows,)
        scaler: fitted StandardScaler
    """
    data = X.values.astype(np.float64)
    labels = y.values.ravel().astype(np.float64)

    # Apply filters
    data = bandpass_filter(data, lowcut, highcut)
    data = notch_filter(data, notch_freq)

    # Normalize
    data, scaler = normalize(data, scaler)

    # Create windows
    windows, window_labels = create_sliding_windows(data, labels, window_size, overlap)

    return windows, window_labels, scaler
