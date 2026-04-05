"""
Imagined Speech EEG Classification Module

Loads Kumar's Imagined Speech EEG dataset (EDF files) and trains
SVM, Random Forest, and 1D-CNN classifiers for 10-class character
classification (A, C, F, H, J, M, P, S, T, Y).

Uses the same 14 Emotiv EPOC channels at 128 Hz as the eye-state dataset,
enabling direct comparison between the blink-Morse and imagined-speech
BCI paradigms.
"""

import os
import glob
import time
import numpy as np
import mne
import joblib
from typing import Tuple, Dict, List, Any, Optional

from scipy.signal import butter, filtfilt, iirnotch
from scipy import stats
from scipy.fft import rfft, rfftfreq

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Constants ────────────────────────────────────────────────────────────────

EEG_CHANNELS = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
SAMPLING_RATE = 128
CHARACTERS = ['A', 'C', 'F', 'H', 'J', 'M', 'P', 'S', 'T', 'Y']
N_CLASSES = len(CHARACTERS)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        'Imagined_speech_EEG_edf', 'Char')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                          'models', 'imagined_speech')


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_edf_trial(filepath: str) -> np.ndarray:
    """Load a single EDF file and extract the 14 EEG channels.

    Returns:
        data: (n_samples, 14) array of EEG values
    """
    raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
    eeg_data = []
    for ch in EEG_CHANNELS:
        idx = raw.ch_names.index(ch)
        eeg_data.append(raw.get_data()[idx])
    return np.array(eeg_data).T  # (n_samples, 14)


def load_all_trials(data_dir: str = DATA_DIR) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Load all character EDF files.

    Returns:
        trials: list of (n_samples, 14) arrays, one per trial
        labels: (n_trials,) character labels as integers 0-9
        subject_ids: (n_trials,) subject index per trial
    """
    trials = []
    labels = []
    subject_ids = []
    label_encoder = LabelEncoder()
    label_encoder.fit(CHARACTERS)

    pattern = os.path.join(data_dir, 'name*_*.edf')
    files = sorted(glob.glob(pattern))

    for filepath in files:
        fname = os.path.basename(filepath)
        # Parse: name{subject_id}_{character}.edf
        name_part = fname.replace('.edf', '')
        parts = name_part.split('_', 1)
        subject_str = parts[0].replace('name', '')
        char = parts[1]

        if char not in CHARACTERS:
            continue

        subject_id = int(subject_str)
        data = load_edf_trial(filepath)
        trials.append(data)
        labels.append(label_encoder.transform([char])[0])
        subject_ids.append(subject_id)

    labels = np.array(labels)
    subject_ids = np.array(subject_ids)
    print(f"Loaded {len(trials)} trials from {len(np.unique(subject_ids))} subjects")
    print(f"  Characters: {CHARACTERS}")
    print(f"  Samples per trial: ~{np.mean([t.shape[0] for t in trials]):.0f}")
    print(f"  Label distribution: {dict(zip(CHARACTERS, np.bincount(labels)))}")
    return trials, labels, subject_ids


# ── Preprocessing ────────────────────────────────────────────────────────────

def bandpass_filter(data: np.ndarray, lowcut: float = 1.0, highcut: float = 40.0,
                    fs: int = SAMPLING_RATE, order: int = 4) -> np.ndarray:
    """Bandpass filter for imagined speech (1-40 Hz to capture relevant bands)."""
    nyquist = 0.5 * fs
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
    filtered = np.zeros_like(data)
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered


def notch_filter(data: np.ndarray, freq: float = 50.0,
                 fs: int = SAMPLING_RATE, quality: float = 30.0) -> np.ndarray:
    """Remove powerline interference."""
    b, a = iirnotch(freq, quality, fs)
    filtered = np.zeros_like(data)
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered


def preprocess_trial(data: np.ndarray) -> np.ndarray:
    """Apply bandpass + notch filter to a single trial."""
    data = bandpass_filter(data)
    data = notch_filter(data)
    return data


# ── Feature Extraction ───────────────────────────────────────────────────────

def _band_power(fft_mag: np.ndarray, freqs: np.ndarray,
                low: float, high: float) -> float:
    """Compute power in a specific frequency band."""
    mask = (freqs >= low) & (freqs <= high)
    return np.sum(fft_mag[mask] ** 2) if np.any(mask) else 0.0


def extract_trial_features(trial: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """Extract time-domain and frequency-domain features from a full trial.

    For each of the 14 channels, extracts:
    - Time: mean, std, min, max, kurtosis, skewness, zero-crossing rate
    - Frequency: delta, theta, alpha, beta, gamma band powers + dominant freq

    Returns:
        features: (n_features,) flat array
    """
    features = []
    freqs = rfftfreq(trial.shape[0], d=1.0 / fs)

    for ch in range(trial.shape[1]):
        signal = trial[:, ch]

        # Time-domain
        features.extend([
            np.mean(signal),
            np.std(signal),
            np.min(signal),
            np.max(signal),
            float(stats.kurtosis(signal)),
            float(stats.skew(signal)),
            np.sum(np.abs(np.diff(np.sign(signal))) > 0) / len(signal),  # ZCR
        ])

        # Frequency-domain
        fft_mag = np.abs(rfft(signal))
        features.extend([
            _band_power(fft_mag, freqs, 0.5, 4.0),    # Delta
            _band_power(fft_mag, freqs, 4.0, 8.0),    # Theta
            _band_power(fft_mag, freqs, 8.0, 13.0),   # Alpha
            _band_power(fft_mag, freqs, 13.0, 30.0),  # Beta
            _band_power(fft_mag, freqs, 30.0, 40.0),  # Gamma
            np.sum(fft_mag ** 2),                       # Total power
            freqs[np.argmax(fft_mag[1:]) + 1] if len(fft_mag) > 1 else 0.0,
        ])

    return np.array(features)


def extract_windowed_features(trial: np.ndarray, window_size: int = 256,
                              overlap: float = 0.5, fs: int = SAMPLING_RATE) -> np.ndarray:
    """Extract features from overlapping windows within a trial.

    Returns:
        features: (n_windows, n_features) array
    """
    step = int(window_size * (1 - overlap))
    n_windows = max(1, (trial.shape[0] - window_size) // step + 1)

    all_features = []
    for i in range(n_windows):
        start = i * step
        end = start + window_size
        if end > trial.shape[0]:
            break
        window = trial[start:end]
        all_features.append(extract_trial_features(window, fs))

    return np.array(all_features)


def build_feature_matrix(trials: List[np.ndarray], labels: np.ndarray,
                         subject_ids: np.ndarray,
                         use_windows: bool = True,
                         window_size: int = 256,
                         overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build feature matrix from all trials.

    If use_windows=True, each trial is split into overlapping windows,
    each window becomes a sample (with the trial's label).
    If use_windows=False, one feature vector per trial.

    Returns:
        X: (n_samples, n_features)
        y: (n_samples,) labels
        groups: (n_samples,) subject IDs (for leave-one-subject-out CV)
    """
    X_list, y_list, g_list = [], [], []

    for trial, label, subj in zip(trials, labels, subject_ids):
        trial_proc = preprocess_trial(trial)

        if use_windows:
            feats = extract_windowed_features(trial_proc, window_size, overlap)
            X_list.append(feats)
            y_list.extend([label] * len(feats))
            g_list.extend([subj] * len(feats))
        else:
            feats = extract_trial_features(trial_proc)
            X_list.append(feats.reshape(1, -1))
            y_list.append(label)
            g_list.append(subj)

    X = np.vstack(X_list)
    y = np.array(y_list)
    groups = np.array(g_list)
    return X, y, groups


# ── CNN for Imagined Speech ──────────────────────────────────────────────────

class ImaginedSpeechCNN(nn.Module):
    """1D-CNN for 10-class imagined character classification.

    Input: (batch, 14 channels, n_timesteps)
    Output: (batch, 10) logits
    """

    def __init__(self, n_channels: int = 14, n_classes: int = N_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ELU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def prepare_cnn_data(trials: List[np.ndarray], labels: np.ndarray,
                     subject_ids: np.ndarray,
                     target_length: int = 1536) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare trial data for CNN: preprocess, pad/truncate, transpose.

    Returns:
        X: (n_trials, 14, target_length)
        y: (n_trials,) labels
        groups: (n_trials,) subject IDs
    """
    X_list = []
    for trial in trials:
        trial_proc = preprocess_trial(trial)

        # Pad or truncate to target_length
        if trial_proc.shape[0] < target_length:
            pad = np.zeros((target_length - trial_proc.shape[0], trial_proc.shape[1]))
            trial_proc = np.vstack([trial_proc, pad])
        else:
            trial_proc = trial_proc[:target_length]

        X_list.append(trial_proc.T)  # (14, target_length)

    return np.array(X_list), labels, subject_ids


def train_cnn(X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              n_epochs: int = 150, batch_size: int = 16,
              lr: float = 0.001, patience: int = 25) -> Tuple[ImaginedSpeechCNN, Dict]:
    """Train 1D-CNN for imagined speech classification."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_tr = torch.FloatTensor(X_train).to(device)
    y_tr = torch.LongTensor(y_train).to(device)
    X_v = torch.FloatTensor(X_val).to(device)
    y_v = torch.LongTensor(y_val).to(device)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr),
                              batch_size=batch_size, shuffle=True)

    model = ImaginedSpeechCNN(n_channels=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)

    best_val_f1 = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(y_tr)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_v)
            val_loss = criterion(val_logits, y_v).item()
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
            val_f1 = f1_score(y_val, val_preds, average='macro', zero_division=0)

        scheduler.step(val_loss)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs} — loss: {epoch_loss:.4f}, "
                  f"val_loss: {val_loss:.4f}, val_f1: {val_f1:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(X_v).cpu().numpy()
        val_preds = val_logits.argmax(axis=1)

    metrics = evaluate_multiclass(y_val, val_preds)
    return model, metrics


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_multiclass(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute multi-class classification metrics."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'report': classification_report(y_true, y_pred,
                                        target_names=CHARACTERS, zero_division=0),
    }


def measure_latency(predict_fn, x_sample: np.ndarray, n_runs: int = 100) -> float:
    """Measure average inference latency in milliseconds."""
    for _ in range(10):
        predict_fn(x_sample)
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        predict_fn(x_sample)
        times.append((time.perf_counter() - start) * 1000)
    return np.mean(times)


# ── Training Pipeline ────────────────────────────────────────────────────────

def subject_split(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  test_ratio: float = 0.3, seed: int = 42
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data by subject: some subjects for train, rest for test.

    This is the proper way to evaluate BCI — test on unseen subjects.
    """
    unique_subjects = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_subjects)

    n_test = max(1, int(len(unique_subjects) * test_ratio))
    test_subjects = set(unique_subjects[:n_test])
    train_subjects = set(unique_subjects[n_test:])

    train_mask = np.isin(groups, list(train_subjects))
    test_mask = np.isin(groups, list(test_subjects))

    print(f"  Train subjects: {sorted(train_subjects)} ({train_mask.sum()} samples)")
    print(f"  Test subjects:  {sorted(test_subjects)} ({test_mask.sum()} samples)")

    return X[train_mask], y[train_mask], X[test_mask], y[test_mask]


def train_all_imagined_speech(data_dir: str = DATA_DIR) -> Dict[str, Dict]:
    """Train and evaluate all classifiers on imagined speech data.

    Returns dict of results per model with test metrics.
    """
    print("=" * 60)
    print(" IMAGINED SPEECH CLASSIFICATION PIPELINE")
    print("=" * 60)
    print()

    # ── Load data ──
    print("Loading data...")
    trials, labels, subject_ids = load_all_trials(data_dir)
    print()

    results = {}

    # ══════════════════════════════════════════════════════════════
    # Feature-based models (SVM, RF)
    # ══════════════════════════════════════════════════════════════
    print("Extracting features (windowed)...")
    X_feat, y_feat, groups_feat = build_feature_matrix(
        trials, labels, subject_ids,
        use_windows=True, window_size=256, overlap=0.5
    )
    print(f"  Feature matrix: {X_feat.shape}")
    print()

    # Subject-based split
    X_tr, y_tr, X_te, y_te = subject_split(X_feat, y_feat, groups_feat)
    print()

    # Normalize
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Handle NaN/Inf from feature extraction
    X_tr_s = np.nan_to_num(X_tr_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_te_s = np.nan_to_num(X_te_s, nan=0.0, posinf=0.0, neginf=0.0)

    # ── SVM ──
    print("=" * 55)
    print(" Training SVM (RBF kernel)")
    print("=" * 55)
    svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
    svm.fit(X_tr_s, y_tr)
    y_pred = svm.predict(X_te_s)
    svm_metrics = evaluate_multiclass(y_te, y_pred)
    lat = measure_latency(lambda x: svm.predict(x), X_te_s[:1])
    svm_metrics['latency_ms'] = lat
    print(f"  Accuracy: {svm_metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {svm_metrics['f1']:.4f}")
    print(f"  Latency: {lat:.2f} ms/sample")
    results['svm'] = svm_metrics
    print()

    # ── Random Forest ──
    print("=" * 55)
    print(" Training Random Forest")
    print("=" * 55)
    rf = RandomForestClassifier(n_estimators=300, max_depth=None,
                                min_samples_split=2, random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_tr)
    y_pred = rf.predict(X_te_s)
    rf_metrics = evaluate_multiclass(y_te, y_pred)
    lat = measure_latency(lambda x: rf.predict(x), X_te_s[:1])
    rf_metrics['latency_ms'] = lat
    print(f"  Accuracy: {rf_metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {rf_metrics['f1']:.4f}")
    print(f"  Latency: {lat:.2f} ms/sample")
    results['rf'] = rf_metrics
    print()

    # ══════════════════════════════════════════════════════════════
    # CNN (operates on raw preprocessed trials)
    # ══════════════════════════════════════════════════════════════
    print("=" * 55)
    print(" Training 1D-CNN (PyTorch)")
    print("=" * 55)
    X_cnn, y_cnn, groups_cnn = prepare_cnn_data(trials, labels, subject_ids)

    # Normalize per-channel across all trials
    n_trials, n_ch, n_time = X_cnn.shape
    X_flat = X_cnn.reshape(n_trials, -1)
    cnn_scaler = StandardScaler()
    X_flat = cnn_scaler.fit_transform(X_flat)
    X_cnn_norm = X_flat.reshape(n_trials, n_ch, n_time)

    # Subject split for CNN
    X_tr_c, y_tr_c, X_te_c, y_te_c = subject_split(
        X_cnn_norm, y_cnn, groups_cnn
    )

    # Further split train into train/val (80/20 of train subjects)
    n_val = max(1, int(len(y_tr_c) * 0.2))
    indices = np.random.RandomState(42).permutation(len(y_tr_c))
    val_idx = indices[:n_val]
    tr_idx = indices[n_val:]
    X_val_c = X_tr_c[val_idx]
    y_val_c = y_tr_c[val_idx]
    X_tr_c = X_tr_c[tr_idx]
    y_tr_c = y_tr_c[tr_idx]

    print(f"  CNN data — Train: {len(y_tr_c)}, Val: {len(y_val_c)}, Test: {len(y_te_c)}")
    cnn_model, cnn_metrics = train_cnn(X_tr_c, y_tr_c, X_val_c, y_val_c)

    # Test
    device = next(cnn_model.parameters()).device
    cnn_model.eval()
    with torch.no_grad():
        logits = cnn_model(torch.FloatTensor(X_te_c).to(device)).cpu().numpy()
        preds = logits.argmax(axis=1)
    cnn_test = evaluate_multiclass(y_te_c, preds)

    cnn_model.cpu()
    sample = torch.FloatTensor(X_te_c[:1])
    lat = measure_latency(lambda x: cnn_model(x), sample)
    cnn_test['latency_ms'] = lat
    print(f"  Test Accuracy: {cnn_test['accuracy']:.4f}")
    print(f"  Test F1 (macro): {cnn_test['f1']:.4f}")
    print(f"  Latency: {lat:.2f} ms/trial")
    results['cnn'] = cnn_test

    # ── Save models ──
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(svm, os.path.join(MODELS_DIR, 'svm_imagined.pkl'))
    joblib.dump(rf, os.path.join(MODELS_DIR, 'rf_imagined.pkl'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler_imagined.pkl'))
    torch.save(cnn_model.state_dict(), os.path.join(MODELS_DIR, 'cnn_imagined.pt'))
    print(f"\n  Models saved to {MODELS_DIR}")

    # ── Summary ──
    print()
    print("=" * 60)
    print(" IMAGINED SPEECH RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Task: 10-class classification ({', '.join(CHARACTERS)})")
    print(f"  Chance level: {1/N_CLASSES:.1%}")
    print()
    print(f"  {'Model':>5} | {'Accuracy':>8} | {'F1 (macro)':>10} | {'Latency':>10}")
    print("  " + "-" * 50)
    for name in ['svm', 'rf', 'cnn']:
        m = results[name]
        print(f"  {name.upper():>5} | {m['accuracy']:>8.4f} | {m['f1']:>10.4f} | "
              f"{m['latency_ms']:>8.2f} ms")

    return results
