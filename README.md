# EEG Blink-to-Text Communication System

A complete software-only Brain-Computer Interface (BCI) that converts EEG eye-open/eye-closed signals into text using blink duration encoding. This is an assistive communication tool designed for people with severe motor disabilities (ALS, locked-in syndrome).

## How It Works

```
Raw EEG Signal (14 channels, 128 Hz)
        │
        ▼
┌─────────────────┐
│   Normalizer    │  StandardScaler on 14 EEG channels
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Classifier    │  SVM / Random Forest / 1D-CNN
│  (Eye State)    │  Output: 0 = open, 1 = closed
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Blink Detector  │  Duration-based classification:
│                 │  150-400ms → DOT (.)
│                 │  400-1000ms → DASH (-)
│                 │  >1500ms → WORD SEPARATOR
│                 │  >3000ms → CLEAR
│                 │  Open gap >800ms → LETTER SEP
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Morse Decoder   │  International Morse Code lookup
│                 │  Backspace: 8 rapid dots
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Text-to-Speech  │  pyttsx3 (offline)
└─────────────────┘
```

## Results

| Model | Accuracy | F1 Score | ROC-AUC | Latency |
|-------|----------|----------|---------|---------|
| SVM (RBF) | 77.5% | 70.6% | 84.3% | 0.28 ms |
| Random Forest | 87.7% | 85.1% | 94.6% | 37.2 ms |
| **1D-CNN** | **94.3%** | **93.3%** | **97.4%** | **0.20 ms** |

The 1D-CNN achieves the best performance with sub-millisecond inference latency, making it suitable for real-time BCI applications.

## Dataset

**UCI EEG Eye State Dataset** (ID: 264)
- 14,980 samples recorded at 128 Hz (~117 seconds)
- 14 Emotiv EPOC EEG channels: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4
- Binary labels: 0 = eyes open, 1 = eyes closed
- Source: Oliver Roesler, 2013
- License: CC BY 4.0
- [UCI ML Repository Link](https://archive.ics.uci.edu/dataset/264/eeg+eye+state)

## Installation

```bash
# Clone the project
cd eeg-blink-to-text

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run the Web Dashboard
```bash
streamlit run src/app.py
```
This launches the full interactive dashboard with:
- Real-time EEG signal visualization
- Eye state classifier (SVM / RF / CNN)
- Blink event detection and Morse decoding
- Manual input mode for testing
- Demo mode with pre-loaded text
- Model evaluation with metrics and ROC curves

### Train Models (if models/ is empty)
```python
from ucimlrepo import fetch_ucirepo
from src.classifier import train_all_models

eeg = fetch_ucirepo(id=264)
X = eeg.data.features.values
y = eeg.data.targets.values.ravel()

results = train_all_models(X, y)
```

### Run Tests
```bash
python -m pytest tests/ -v
```

## Project Structure

```
eeg-blink-to-text/
├── data/                        # Data directory
├── models/                      # Saved trained models
│   ├── svm_model.pkl
│   ├── rf_model.pkl
│   ├── cnn_model.pt
│   └── scaler.pkl
├── src/
│   ├── preprocessing.py         # Bandpass/notch filters, normalization, windowing
│   ├── feature_extraction.py    # Time & frequency domain features
│   ├── classifier.py            # SVM, Random Forest, 1D-CNN training & eval
│   ├── blink_detector.py        # Duration-based blink event classification
│   ├── morse_decoder.py         # Morse code → text decoding
│   ├── text_to_speech.py        # pyttsx3 offline TTS
│   ├── pipeline.py              # End-to-end pipeline integration
│   └── app.py                   # Streamlit web dashboard
├── notebooks/
│   └── exploration.ipynb        # EDA notebook
├── tests/
│   ├── test_blink_detector.py   # 10 unit tests
│   └── test_morse_decoder.py    # 16 unit tests
├── requirements.txt
└── README.md
```

## Key Features

- **Three classifiers compared**: SVM, Random Forest, and 1D-CNN with full metrics
- **Configurable blink thresholds**: Adjustable via sidebar for different users
- **Complete Morse Code support**: A-Z, 0-9, punctuation, plus backspace and clear commands
- **Real-time simulation**: Processes EEG data at configurable speed with live visualization
- **Manual input mode**: Test the Morse decoder independently via button clicks
- **Demo mode**: Instantly see any text decoded from Morse
- **Text-to-Speech**: Offline speech synthesis with pyttsx3
- **26 unit tests**: Full coverage of blink detection and Morse decoding

## Technical Details

### Classifier Architecture (1D-CNN)

The CNN uses a context-window approach: each EEG sample is classified using 7 surrounding samples on each side (15-sample context window at 128 Hz).

```
Input: (batch, 14 channels, 15 timesteps)
  → Conv1d(14→64, k=3) → BN → ELU
  → Conv1d(64→128, k=3) → BN → ELU
  → AdaptiveAvgPool1d(1)
  → Linear(128→64) → ELU → Dropout(0.3)
  → Linear(64→1)
```

Trained with BCEWithLogitsLoss, Adam optimizer, ReduceLROnPlateau scheduler, and early stopping on validation F1 score.

### Data Splitting Strategy

Uses block-shuffled splitting: data is divided into contiguous blocks of 10 samples, blocks are shuffled, then assigned to train (70%) / validation (15%) / test (15%). This prevents information leakage from adjacent samples while maintaining balanced class distributions across splits.

## Future Work

- Integration with real-time EEG hardware (OpenBCI, Emotiv EPOC)
- Adaptive threshold learning based on individual user blink patterns
- Predictive text / autocomplete to increase communication speed
- Multi-language Morse code support
- Attention-based neural network architectures
- Transfer learning across subjects

## Citation

```
Roesler, O. (2013). EEG Eye State. UCI Machine Learning Repository.
https://doi.org/10.24432/C57G7J
```

## License

MIT License
