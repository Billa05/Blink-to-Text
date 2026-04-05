# EEG Blink-to-Text Communication System

A complete software-only Brain-Computer Interface (BCI) that converts EEG eye-open/eye-closed signals into text using blink duration encoding. This is an assistive communication tool designed for people with severe motor disabilities (ALS, locked-in syndrome).

Includes a **comparison with imagined speech BCI** — a second paradigm where the system attempts to classify which letter a person is thinking, demonstrating the current gap between practical and research-stage BCI approaches.

## How It Works

```
Raw EEG Signal (14 channels, 128 Hz)
        |
        v
+-------------------+
|   Normalizer      |  StandardScaler on 14 EEG channels
+--------+----------+
         |
         v
+-------------------+
|   Classifier      |  SVM / Random Forest / 1D-CNN
|  (Eye State)      |  Output: 0 = open, 1 = closed
+--------+----------+
         |
         v
+-------------------+
| Blink Detector    |  Duration-based classification:
|                   |  150-400ms  -> DOT (.)
|                   |  400-1000ms -> DASH (-)
|                   |  >1500ms   -> WORD SEPARATOR
|                   |  >3000ms   -> CLEAR
|                   |  Open gap >800ms -> LETTER SEP
+--------+----------+
         |
         v
+-------------------+
| Morse Decoder     |  International Morse Code lookup
|                   |  Backspace: 8 rapid dots
+--------+----------+
         |
         v
+-------------------+
| Text-to-Speech    |  pyttsx3 (offline)
+-------------------+
```

## Results

### Blink-Morse System (Eye State Classification)

| Model | Accuracy | F1 Score | ROC-AUC | Latency |
|-------|----------|----------|---------|---------|
| SVM (RBF) | 77.5% | 70.6% | 84.3% | 0.28 ms |
| Random Forest | 87.7% | 85.1% | 94.6% | 37.2 ms |
| **1D-CNN** | **94.3%** | **93.3%** | **97.4%** | **0.20 ms** |

The 1D-CNN achieves the best performance with sub-millisecond inference latency, making it suitable for real-time BCI applications.

### Imagined Speech System (Character Classification)

| Model | Accuracy | F1 (macro) | Chance Level | Latency |
|-------|----------|------------|-------------|---------|
| SVM (RBF) | 9.6% | 9.5% | 10.0% | 0.24 ms |
| Random Forest | 9.6% | 8.8% | 10.0% | 66.6 ms |
| 1D-CNN | 8.3% | 1.7% | 10.0% | 1.55 ms |

All imagined speech models perform at or below chance level on unseen subjects, confirming that EEG-based imagined character decoding remains an unsolved research problem.

### BCI Paradigm Comparison

| Metric | Blink-Morse | Imagined Speech |
|--------|-------------|-----------------|
| Classes | 26 (full alphabet) | 10 (A,C,F,H,J,M,P,S,T,Y) |
| Effective accuracy | 79.1% | 9.6% |
| Time per character | 2.4 sec | 12.0 sec |
| ITR (bits/min) | 74.7 | ~0 |
| Effective chars/min | 19.8 | 0.5 |
| Status | **Practical today** | Research-stage |

## Datasets

### UCI EEG Eye State Dataset (Blink System)
- 14,980 samples recorded at 128 Hz (~117 seconds)
- 14 Emotiv EPOC EEG channels: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4
- Binary labels: 0 = eyes open, 1 = eyes closed
- Source: Oliver Roesler, 2013
- License: CC BY 4.0
- [UCI ML Repository Link](https://archive.ics.uci.edu/dataset/264/eeg+eye+state)

### Kumar's Imagined Speech EEG Dataset (Imagined Speech System)
- 230 trials (23 subjects x 10 characters) recorded at 128 Hz (~12 sec/trial)
- Same 14 Emotiv EPOC EEG channels
- 10 character classes: A, C, F, H, J, M, P, S, T, Y
- Format: EDF (European Data Format)
- [Kaggle Dataset Link](https://www.kaggle.com/datasets/ignazio/kumars-eeg-imagined-speech)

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

### Run Imagined Speech Comparison
```bash
python -m src.run_imagined_speech
```
Trains all three classifiers on the imagined speech dataset, evaluates on unseen subjects, and prints a side-by-side comparison with the blink-Morse system.

### Train Eye State Models (if models/ is empty)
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
+-- models/                          # Saved trained models
|   +-- svm_model.pkl
|   +-- rf_model.pkl
|   +-- cnn_model.pt
|   +-- scaler.pkl
|   +-- imagined_speech/             # Imagined speech models
|       +-- svm_imagined.pkl
|       +-- rf_imagined.pkl
|       +-- cnn_imagined.pt
|       +-- scaler_imagined.pkl
+-- src/
|   +-- preprocessing.py             # Bandpass/notch filters, normalization, windowing
|   +-- feature_extraction.py        # Time & frequency domain features
|   +-- classifier.py                # SVM, Random Forest, 1D-CNN training & eval
|   +-- blink_detector.py            # Duration-based blink event classification
|   +-- morse_decoder.py             # Morse code -> text decoding
|   +-- text_to_speech.py            # pyttsx3 offline TTS
|   +-- pipeline.py                  # End-to-end pipeline integration
|   +-- app.py                       # Streamlit web dashboard
|   +-- imagined_speech.py           # Imagined speech data loader & classifiers
|   +-- comparison.py                # BCI paradigm comparison (ITR, metrics)
|   +-- run_imagined_speech.py       # Run imagined speech training + comparison
+-- Imagined_speech_EEG_edf/         # Kumar's imagined speech dataset
|   +-- Char/                        # 10 characters x 23 subjects (EDF files)
|   +-- Digit/                       # 10 digits x 25 subjects
|   +-- Image/                       # 10 objects x 23 subjects
+-- notebooks/
|   +-- exploration.ipynb            # EDA notebook
+-- tests/
|   +-- test_blink_detector.py       # 10 unit tests
|   +-- test_morse_decoder.py        # 16 unit tests
+-- requirements.txt
+-- README.md
+-- explanation.md                   # Complete project explanation
```

## Key Features

- **Two BCI paradigms compared**: Blink-Morse (practical) vs Imagined Speech (research)
- **Three classifiers per paradigm**: SVM, Random Forest, and 1D-CNN with full metrics
- **Information Transfer Rate (ITR)**: Standard BCI metric for fair comparison
- **Subject-independent evaluation**: Imagined speech tested on unseen subjects
- **Configurable blink thresholds**: Adjustable via sidebar for different users
- **Complete Morse Code support**: A-Z, 0-9, punctuation, plus backspace and clear commands
- **Real-time simulation**: Processes EEG data at configurable speed with live visualization
- **Manual input mode**: Test the Morse decoder independently via button clicks
- **Demo mode**: Instantly see any text decoded from Morse
- **Text-to-Speech**: Offline speech synthesis with pyttsx3
- **26 unit tests**: Full coverage of blink detection and Morse decoding

## Technical Details

### Classifier Architecture (1D-CNN, Eye State)

The CNN uses a context-window approach: each EEG sample is classified using 7 surrounding samples on each side (15-sample context window at 128 Hz).

```
Input: (batch, 14 channels, 15 timesteps)
  -> Conv1d(14->64, k=3) -> BN -> ELU
  -> Conv1d(64->128, k=3) -> BN -> ELU
  -> AdaptiveAvgPool1d(1)
  -> Linear(128->64) -> ELU -> Dropout(0.3)
  -> Linear(64->1)
```

### Classifier Architecture (1D-CNN, Imagined Speech)

Deeper CNN operating on full 12-second trials for 10-class character classification.

```
Input: (batch, 14 channels, 1536 timesteps)
  -> Conv1d(14->64, k=7) -> BN -> ELU -> MaxPool(2)
  -> Conv1d(64->128, k=5) -> BN -> ELU -> MaxPool(2)
  -> Conv1d(128->256, k=3) -> BN -> ELU
  -> AdaptiveAvgPool1d(1)
  -> Linear(256->128) -> ELU -> Dropout(0.5)
  -> Linear(128->64) -> ELU -> Dropout(0.3)
  -> Linear(64->10)
```

### Data Splitting Strategies

**Eye State (single subject):** Block-shuffled splitting — data divided into contiguous blocks of 10 samples, blocks shuffled, then assigned to train (70%) / validation (15%) / test (15%).

**Imagined Speech (multi-subject):** Subject-based splitting — 17 subjects for training, 6 subjects for testing. This prevents data leakage and evaluates generalization to new users.

## Future Work

- Integration with real-time EEG hardware (OpenBCI, Emotiv EPOC)
- Adaptive threshold learning based on individual user blink patterns
- Predictive text / autocomplete to increase communication speed
- Multi-language Morse code support
- Attention-based neural network architectures (EEGNet, Transformers)
- Transfer learning across subjects for imagined speech
- Within-subject imagined speech classification (personalized models)
- Hybrid BCI combining blink commands with imagined speech

## Citations

```
Roesler, O. (2013). EEG Eye State. UCI Machine Learning Repository.
https://doi.org/10.24432/C57G7J

Kumar, S. et al. EEG Imagined Speech Dataset.
https://www.kaggle.com/datasets/ignazio/kumars-eeg-imagined-speech
```

## License

MIT License
