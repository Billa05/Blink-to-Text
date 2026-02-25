"""
Eye State Classifier Module

Trains and evaluates SVM, Random Forest, and 1D-CNN models
for binary EEG eye state classification (open vs closed).

SVM and RF operate on per-sample features (14 EEG channels + extracted features).
CNN operates on sliding windows of raw EEG for temporal pattern learning.
"""

import time
import numpy as np
import joblib
import os
from typing import Tuple, Dict, Any, Optional

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')


# ── Data Splitting ─────────────────────────────────────────────────────────

def block_shuffle_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    block_size: int = 64,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Block-shuffled split for time-series data.

    Divides data into contiguous blocks of `block_size` samples,
    shuffles blocks, then assigns to train/val/test. Prevents
    leakage from adjacent samples while ensuring balanced distributions.
    """
    n = len(X)
    n_blocks = n // block_size

    block_indices = np.arange(n_blocks)
    rng = np.random.RandomState(seed)
    rng.shuffle(block_indices)

    n_train = int(n_blocks * train_ratio)
    n_val = int(n_blocks * val_ratio)

    train_blocks = sorted(block_indices[:n_train])
    val_blocks = sorted(block_indices[n_train:n_train + n_val])
    test_blocks = sorted(block_indices[n_train + n_val:])

    def blocks_to_idx(blocks):
        idx = []
        for b in blocks:
            idx.extend(range(b * block_size, (b + 1) * block_size))
        return np.array(idx)

    tr = blocks_to_idx(train_blocks)
    va = blocks_to_idx(val_blocks)
    te = blocks_to_idx(test_blocks)

    return X[tr], y[tr], X[va], y[va], X[te], y[te]


# ── Evaluation ─────────────────────────────────────────────────────────────

def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Compute all classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'report': classification_report(y_true, y_pred, target_names=['Open', 'Closed']),
    }
    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
    return metrics


def measure_latency(predict_fn, x_sample: np.ndarray, n_runs: int = 100) -> float:
    """Measure average inference latency in milliseconds."""
    # Warmup
    for _ in range(10):
        predict_fn(x_sample)
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        predict_fn(x_sample)
        times.append((time.perf_counter() - start) * 1000)
    return np.mean(times)


# ── SVM ────────────────────────────────────────────────────────────────────

def train_svm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray
) -> Tuple[SVC, Dict]:
    """Train SVM with RBF kernel using GridSearchCV."""
    param_grid = {
        'C': [1, 10, 100],
        'gamma': ['scale', 0.01, 0.001],
        'kernel': ['rbf'],
    }
    grid = GridSearchCV(
        SVC(probability=True, random_state=42, cache_size=500),
        param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=0
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_

    y_pred = best.predict(X_val)
    y_prob = best.predict_proba(X_val)[:, 1]
    metrics = evaluate_model(y_val, y_pred, y_prob)
    metrics['best_params'] = grid.best_params_
    return best, metrics


# ── Random Forest ──────────────────────────────────────────────────────────

def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray
) -> Tuple[RandomForestClassifier, Dict]:
    """Train Random Forest with hyperparameter search."""
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [15, 25, None],
        'min_samples_split': [2, 5],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=0
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_

    y_pred = best.predict(X_val)
    y_prob = best.predict_proba(X_val)[:, 1]
    metrics = evaluate_model(y_val, y_pred, y_prob)
    metrics['best_params'] = grid.best_params_
    return best, metrics


# ── 1D-CNN (PyTorch) ──────────────────────────────────────────────────────

class EEGNet1D(nn.Module):
    """Neural network for EEG eye state classification.

    Uses a 1D-CNN on context windows: each sample is classified using
    a window of surrounding samples to capture temporal patterns.
    Input: (batch, n_channels, context_size)
    """

    def __init__(self, n_channels: int = 14, context_size: int = 15):
        super().__init__()
        self.context_size = context_size
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ELU(),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ELU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),

            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def create_context_samples(
    X: np.ndarray, y: np.ndarray, context: int = 7
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each sample, create a context window of (2*context+1) surrounding samples.
    Returns shape (n_valid, n_channels, 2*context+1), labels (n_valid,)
    """
    n, ch = X.shape
    size = 2 * context + 1
    out_x = np.zeros((n - 2 * context, ch, size))
    out_y = y[context:n - context].copy()
    for i in range(context, n - context):
        out_x[i - context] = X[i - context:i + context + 1].T
    return out_x, out_y


def train_cnn(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    n_epochs: int = 100,
    batch_size: int = 128,
    lr: float = 0.001,
    patience: int = 15
) -> Tuple[EEGNet1D, Dict]:
    """Train 1D-CNN. X shape: (n_samples, n_channels, context_size)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_tr = torch.FloatTensor(X_train).to(device)
    y_tr = torch.FloatTensor(y_train).to(device)
    X_v = torch.FloatTensor(X_val).to(device)
    y_v = torch.FloatTensor(y_val).to(device)

    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True
    )

    context_size = X_train.shape[2]
    model = EEGNet1D(n_channels=X_train.shape[1], context_size=context_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_f1 = -1.0
    best_state = None
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}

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
            val_preds = (torch.sigmoid(val_logits) > 0.5).float()
            val_acc = (val_preds == y_v).float().mean().item()
            val_f1 = f1_score(y_val, val_preds.cpu().numpy(), zero_division=0)

        scheduler.step(val_loss)
        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs} — loss: {epoch_loss:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}, val_f1: {val_f1:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(X_v).cpu().numpy()
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -50, 50)))
        val_pred = (val_prob > 0.5).astype(int)

    metrics = evaluate_model(y_val.astype(int), val_pred, val_prob)
    metrics['history'] = history
    return model, metrics


# ── Save / Load ────────────────────────────────────────────────────────────

def save_model(model: Any, name: str):
    """Save a trained model to the models/ directory."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, name)
    if isinstance(model, nn.Module):
        torch.save(model.state_dict(), path)
    else:
        joblib.dump(model, path)
    print(f"  Saved → {path}")


def save_scaler(scaler: StandardScaler, name: str = 'scaler.pkl'):
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODELS_DIR, name))


def load_sklearn_model(name: str):
    return joblib.load(os.path.join(MODELS_DIR, name))


def load_cnn_model(name: str, n_channels: int = 14, context_size: int = 15) -> EEGNet1D:
    path = os.path.join(MODELS_DIR, name)
    model = EEGNet1D(n_channels, context_size)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    return model


def load_scaler(name: str = 'scaler.pkl') -> StandardScaler:
    return joblib.load(os.path.join(MODELS_DIR, name))


# ── Main Training Entrypoint ──────────────────────────────────────────────

def train_all_models(X_raw: np.ndarray, y_raw: np.ndarray) -> Dict[str, Dict]:
    """
    Train all three classifiers end-to-end.

    Args:
        X_raw: (n_samples, 14) raw EEG values (already filtered)
        y_raw: (n_samples,) binary labels
    """
    from src.preprocessing import bandpass_filter, notch_filter

    results = {}

    # ── Block-shuffle split on raw samples ──
    # Note: Emotiv EPOC outputs pre-processed values; aggressive filtering
    # destroys discriminative info. We normalize instead.
    data = X_raw.astype(np.float64)
    X_tr, y_tr, X_va, y_va, X_te, y_te = block_shuffle_split(data, y_raw, block_size=10)

    # Normalize using train statistics only
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    X_te = scaler.transform(X_te)
    save_scaler(scaler)

    print(f"Split — Train: {len(y_tr)}, Val: {len(y_va)}, Test: {len(y_te)}")
    print(f"  Train balance: open={int((y_tr==0).sum())}, closed={int((y_tr==1).sum())}")
    print(f"  Test balance:  open={int((y_te==0).sum())}, closed={int((y_te==1).sum())}")
    print()

    # ──────────────────────────────────────────────────────────────────────
    # 1. SVM
    # ──────────────────────────────────────────────────────────────────────
    print("=" * 55)
    print(" Training SVM (RBF kernel + GridSearchCV)")
    print("=" * 55)
    svm_model, svm_val = train_svm(X_tr, y_tr, X_va, y_va)
    y_pred = svm_model.predict(X_te)
    y_prob = svm_model.predict_proba(X_te)[:, 1]
    svm_test = evaluate_model(y_te, y_pred, y_prob)
    lat = measure_latency(lambda x: svm_model.predict(x), X_te[:1].reshape(1, -1))
    save_model(svm_model, 'svm_model.pkl')
    print(f"  Val  — Acc: {svm_val['accuracy']:.4f}  F1: {svm_val['f1']:.4f}")
    print(f"  Test — Acc: {svm_test['accuracy']:.4f}  F1: {svm_test['f1']:.4f}  AUC: {svm_test['roc_auc']:.4f}")
    print(f"  Latency: {lat:.2f} ms/sample")
    results['svm'] = {**svm_val, 'test': svm_test, 'latency_ms': lat}
    print()

    # ──────────────────────────────────────────────────────────────────────
    # 2. Random Forest
    # ──────────────────────────────────────────────────────────────────────
    print("=" * 55)
    print(" Training Random Forest")
    print("=" * 55)
    rf_model, rf_val = train_random_forest(X_tr, y_tr, X_va, y_va)
    y_pred = rf_model.predict(X_te)
    y_prob = rf_model.predict_proba(X_te)[:, 1]
    rf_test = evaluate_model(y_te, y_pred, y_prob)
    lat = measure_latency(lambda x: rf_model.predict(x), X_te[:1].reshape(1, -1))
    save_model(rf_model, 'rf_model.pkl')
    print(f"  Val  — Acc: {rf_val['accuracy']:.4f}  F1: {rf_val['f1']:.4f}")
    print(f"  Test — Acc: {rf_test['accuracy']:.4f}  F1: {rf_test['f1']:.4f}  AUC: {rf_test['roc_auc']:.4f}")
    print(f"  Latency: {lat:.2f} ms/sample")
    results['rf'] = {**rf_val, 'test': rf_test, 'latency_ms': lat}
    print()

    # ──────────────────────────────────────────────────────────────────────
    # 3. 1D-CNN (context windows per sample)
    # ──────────────────────────────────────────────────────────────────────
    print("=" * 55)
    print(" Training 1D-CNN (PyTorch)")
    print("=" * 55)
    # Create context windows from the block-shuffled splits
    ctx = 7  # 7 samples on each side = 15-sample context window
    ctx_tr, cl_tr = create_context_samples(X_tr, y_tr, context=ctx)
    ctx_va, cl_va = create_context_samples(X_va, y_va, context=ctx)
    ctx_te, cl_te = create_context_samples(X_te, y_te, context=ctx)
    print(f"  CNN context samples — Train: {len(cl_tr)}, Val: {len(cl_va)}, Test: {len(cl_te)}")

    cnn_model, cnn_val = train_cnn(ctx_tr, cl_tr, ctx_va, cl_va)

    # Test
    cnn_model.eval()
    device = next(cnn_model.parameters()).device
    with torch.no_grad():
        logits = cnn_model(torch.FloatTensor(ctx_te).to(device)).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        preds = (probs > 0.5).astype(int)
    cnn_test = evaluate_model(cl_te.astype(int), preds, probs)

    # Latency
    cnn_model.cpu()
    sample_w = torch.FloatTensor(ctx_te[:1])
    lat = measure_latency(lambda x: cnn_model(x), sample_w)
    save_model(cnn_model, 'cnn_model.pt')
    print(f"  Val  — Acc: {cnn_val['accuracy']:.4f}  F1: {cnn_val['f1']:.4f}")
    print(f"  Test — Acc: {cnn_test['accuracy']:.4f}  F1: {cnn_test['f1']:.4f}  AUC: {cnn_test['roc_auc']:.4f}")
    print(f"  Latency: {lat:.2f} ms/window")
    results['cnn'] = {**cnn_val, 'test': cnn_test, 'latency_ms': lat}

    # ── Summary ──
    print()
    print("=" * 55)
    print(" RESULTS SUMMARY")
    print("=" * 55)
    print(f"{'Model':>5} | {'Accuracy':>8} | {'F1':>6} | {'ROC-AUC':>7} | {'Latency':>10}")
    print("-" * 55)
    for name in ['svm', 'rf', 'cnn']:
        t = results[name]['test']
        l = results[name]['latency_ms']
        print(f"{name.upper():>5} | {t['accuracy']:>8.4f} | {t['f1']:>6.4f} | {t['roc_auc']:>7.4f} | {l:>8.2f} ms")

    return results
