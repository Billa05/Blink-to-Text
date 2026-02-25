# Phase 1 (First 50%) — Data, AI Training, Blink Detection & Morse Decoding

This covers the **brain and intelligence** of the project — everything that happens behind the scenes to go from raw brain signals to decoded text.

---

## What's in this half?

```
Step 1: Load the EEG dataset
Step 2: Understand the data (EDA)
Step 3: Preprocess the signals
Step 4: Train AI models to detect open/closed eyes
Step 5: Detect blink events from AI predictions
Step 6: Convert blink patterns to text using Morse code
```

---

## Step 1: Loading the Dataset

### What we're doing
We download a publicly available EEG dataset from the UCI Machine Learning Repository using a Python library called `ucimlrepo`.

### The code
```python
from ucimlrepo import fetch_ucirepo

eeg_eye_state = fetch_ucirepo(id=264)
X = eeg_eye_state.data.features   # Brain signals (14 columns)
y = eeg_eye_state.data.targets    # Labels: 0=open, 1=closed
```

### What the data looks like

| Sample | AF3 | F7 | F3 | ... | O1 | O2 | ... | AF4 | Label |
|--------|------|------|------|-----|------|------|-----|------|-------|
| 1 | 4329.23 | 4009.23 | 4289.23 | ... | 4148.21 | 4166.67 | ... | 4231.28 | 0 (open) |
| 2 | 4324.62 | 4004.62 | 4293.85 | ... | 4143.59 | 4171.79 | ... | 4226.15 | 1 (closed) |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

- **14,980 rows** = 14,980 individual brain readings (taken 128 times per second for ~117 seconds)
- **14 columns** = 14 EEG sensors on the scalp (named AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4)
- **1 label column** = 0 means eyes were open at that moment, 1 means eyes were closed
- Each number (like 4329.23) is the **electrical voltage** measured by that sensor at that instant

### The sensor positions on the head
```
        AF3 ---- AF4          (forehead)
       /    \  /    \
      F7    F3  F4    F8      (front)
      |    /  \/  \    |
     FC5  /   /\   \ FC6     (front-center)
      |  /   /  \   \  |
      T7    /    \    T8      (temporal/sides)
      |    /      \    |
      P7  /        \  P8     (parietal/back-top)
       \ /          \ /
        O1 -------- O2       (occipital/back - MOST IMPORTANT for eyes)
```

**O1 and O2** (occipital region, back of head) are the most important channels because they sit right above the **visual cortex** — the part of the brain that processes vision. When eyes close, these channels show the biggest change.

### Key numbers from our exploration
- **8,257 samples** with eyes open (55%)
- **6,723 samples** with eyes closed (45%)
- This is reasonably balanced — the AI won't be biased toward one class
- **No missing values**, no infinities — clean data

### File: `notebooks/exploration.ipynb`
This Jupyter notebook contains all the visualizations — signal plots for all 14 channels, class distribution bar chart, correlation heatmap, outlier analysis.

---

## Step 2: Preprocessing (preprocessing.py)

### Why we need preprocessing
Raw EEG signals contain noise — electrical interference from power lines, muscle movements, etc. We need to clean the signals before feeding them to the AI.

### What we built

**a) Bandpass Filter (1-50 Hz)**
```python
from scipy.signal import butter, filtfilt

def bandpass_filter(data, lowcut=1.0, highcut=50.0, fs=128, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered
```

**What this does in simple terms:**
- Brain signals we care about are between 1 Hz and 50 Hz
- Anything below 1 Hz is "DC drift" (slow wandering of the signal baseline) — useless
- Anything above 50 Hz is high-frequency noise — also useless
- The filter keeps only the useful middle range
- `butter` creates a Butterworth filter (a type of smooth filter)
- `filtfilt` applies it forward AND backward so it doesn't shift the signal in time

**b) Notch Filter (50 Hz)**
```python
from scipy.signal import iirnotch

def notch_filter(data, freq=50.0, fs=128, quality=30.0):
    b, a = iirnotch(freq, quality, fs)
    for ch in range(data.shape[1]):
        filtered[:, ch] = filtfilt(b, a, data[:, ch])
    return filtered
```

**What this does:**
- Power lines run at 50 Hz (in Europe/India) or 60 Hz (in USA)
- This electrical interference leaks into EEG recordings
- The notch filter removes ONLY the 50 Hz frequency, keeping everything else
- Think of it as noise-cancelling headphones but for a specific frequency

**c) Normalization (StandardScaler)**
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
normalized = scaler.fit_transform(data)
```

**What this does:**
- Each EEG channel has different value ranges (e.g., AF3 might be around 4300, while O1 might be around 4100)
- StandardScaler transforms every channel so it has **mean = 0** and **standard deviation = 1**
- This way, no channel dominates just because it has bigger numbers
- Formula: `normalized_value = (value - mean) / standard_deviation`

**d) Sliding Windows**
```python
def create_sliding_windows(data, labels, window_size=32, overlap=0.75):
    step = int(window_size * (1 - overlap))  # step = 8
    for i in range(n_windows):
        start = i * step
        windows[i] = data[start:start + window_size]
        # Label = majority vote of samples in window
        window_labels[i] = 1 if mean(labels[start:end]) >= 0.5 else 0
    return windows, window_labels
```

**What this does:**
- Instead of looking at one sample at a time, we group samples into "windows"
- Each window is 32 samples (0.25 seconds of brain activity)
- Windows overlap by 75% — so window 1 is samples 1-32, window 2 is samples 9-40, etc.
- The label for each window is decided by **majority vote** — if more than half the samples are "closed", the window is labeled "closed"

### IMPORTANT: What we learned about preprocessing

**We do NOT use bandpass/notch filters for the final classifier!** Here's why:

The Emotiv EPOC headset (which recorded this data) **already applies its own internal filtering** before outputting the values. The numbers in our dataset (like 4329.23) are not raw brain voltages — they're already processed by the headset.

When we applied our bandpass/notch filters on top, we were **double-filtering** — this destroyed the useful information and accuracy dropped to 60%.

**Solution:** For classification, we ONLY normalize (StandardScaler). The filters remain in `preprocessing.py` for educational purposes and for use with raw EEG data from other devices.

---

## Step 3: Feature Extraction (feature_extraction.py)

### What are features?
A "feature" is a number that summarizes something about a signal. Instead of giving the AI all 128 raw values in a window, we can calculate a few descriptive numbers.

### Time-domain features (7 per channel)

```python
def extract_time_features(window):
    for each channel:
        mean       # average value
        std        # how spread out the values are
        min        # lowest point
        max        # highest point
        kurtosis   # how "peaky" the distribution is
        skewness   # is the distribution lopsided?
        zcr        # zero-crossing rate (how often signal crosses zero)
```

**In simple terms:**
- **Mean** = Is the signal generally high or low?
- **Std** = Is the signal calm or jittery?
- **Min/Max** = What are the extreme values?
- **Kurtosis** = Does the signal have sharp spikes or gentle waves?
- **Skewness** = Is the signal pulled more toward positive or negative?
- **Zero-crossing rate** = How often does the signal flip from positive to negative? Fast-changing signals cross zero more often.

### Frequency-domain features (5 per channel)

```python
from scipy.fft import rfft, rfftfreq

def extract_frequency_features(window):
    freqs = rfftfreq(window_size, d=1.0/128)
    fft_mag = abs(rfft(signal))

    theta_power  = power in 4-8 Hz band
    alpha_power  = power in 8-13 Hz band
    beta_power   = power in 13-30 Hz band
    total_power  = power across all frequencies
    dominant_freq = which frequency is strongest
```

**What is FFT?** (Fast Fourier Transform)
- Every signal is made up of waves at different frequencies mixed together
- FFT separates the signal into its individual frequencies — like a prism splitting white light into a rainbow
- We then measure how much energy (power) is in each frequency band

**Why these specific bands?**
- **Theta (4-8 Hz)** = Associated with drowsiness and relaxation
- **Alpha (8-13 Hz)** = **KEY ONE** — alpha waves INCREASE when eyes are closed! This is the strongest indicator of eye state
- **Beta (13-30 Hz)** = Associated with active thinking and alertness
- When someone closes their eyes, **alpha power goes up** — this is a well-known neuroscience fact called "alpha blocking"

### Total features
- 7 time features x 14 channels = 98
- 5 frequency features x 14 channels = 70
- **Total: 168 features per window**

**Note:** These features are used by SVM and Random Forest. The CNN doesn't need them — it learns its own features directly from raw data.

---

## Step 4: Training the AI Classifiers (classifier.py)

This is the most complex part. We train THREE different AI models and compare them.

### How we split the data

**The problem with time-series data:**
You can't just randomly shuffle EEG data and split it. If sample 100 is in training and sample 101 is in testing, the AI could "cheat" because adjacent samples are almost identical.

But we also can't do a strict time split (first 70% train, last 30% test) because the brain signals change over time (non-stationarity). The last 30% of our recording is mostly eyes-open, so the test set would be unbalanced.

**Our solution: Block-shuffled splitting**
```python
def block_shuffle_split(X, y, block_size=10):
    # 1. Divide all 14,980 samples into blocks of 10
    #    Block 0 = samples 0-9
    #    Block 1 = samples 10-19
    #    Block 2 = samples 20-29
    #    ... etc (1,498 blocks total)

    # 2. Shuffle the block ORDER (not individual samples)
    #    e.g., [Block 742, Block 23, Block 1105, Block 3, ...]

    # 3. Assign: first 70% of blocks → training
    #           next 15% → validation
    #           last 15% → testing
```

**Why this works:**
- Samples within each block stay together (preserving local temporal structure)
- But blocks from different parts of the recording get mixed into all three sets
- So training, validation, and test sets all have similar proportions of open/closed

### Model 1: SVM (Support Vector Machine)

```python
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [1, 10, 100],           # regularization strength
    'gamma': ['scale', 0.01, 0.001],  # kernel width
    'kernel': ['rbf'],           # radial basis function
}
grid = GridSearchCV(SVC(probability=True), param_grid, cv=3, scoring='f1')
grid.fit(X_train, y_train)
```

**How SVM works (simply):**
- Imagine plotting all your data points on a graph
- Points labeled "open" are blue dots, "closed" are red dots
- SVM finds the **best line (or curve)** that separates blue from red with the **maximum margin** (gap) between them
- RBF kernel allows the separator to be a curve, not just a straight line
- **C** controls how strictly it separates (high C = no misclassifications allowed, low C = more flexible)
- **gamma** controls how "curvy" the separator is

**GridSearchCV** tries all combinations of C and gamma (3 x 3 = 9 combinations), tests each with 3-fold cross-validation, and picks the best one.

**Result: 77.5% accuracy**

### Model 2: Random Forest

```python
from sklearn.ensemble import RandomForestClassifier

param_grid = {
    'n_estimators': [100, 200, 300],    # number of trees
    'max_depth': [15, 25, None],         # tree depth limit
    'min_samples_split': [2, 5],         # minimum samples to split
}
grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3, scoring='f1')
grid.fit(X_train, y_train)
```

**How Random Forest works (simply):**
- Imagine you ask 200 different people to make a decision
- Each person (tree) looks at a random subset of the features and makes their own guess: open or closed?
- The final answer is determined by **majority vote** — whatever most trees voted for wins
- Each tree is intentionally given different random subsets of data and features, so they make different mistakes
- When you combine many imperfect decisions, the collective answer is very good (this is called "ensemble learning")

**Why it outperforms SVM here:**
- Random Forest handles non-linear patterns well
- It's robust to noisy features (if some of our 14 channels are useless, trees that use those channels just get outvoted)
- It doesn't need careful parameter tuning

**Result: 87.7% accuracy**

### Model 3: 1D-CNN (Convolutional Neural Network)

This is the most sophisticated model and our best performer.

```python
class EEGNet1D(nn.Module):
    def __init__(self, n_channels=14, context_size=15):
        self.net = nn.Sequential(
            # Layer 1: 14 channels → 64 feature maps
            nn.Conv1d(14, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ELU(),

            # Layer 2: 64 → 128 feature maps
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ELU(),

            # Compress to single value per feature map
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),

            # Final decision layers
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),  # single output: open or closed
        )
```

**How the CNN works (simply):**

**Input:** For each EEG sample, we take that sample plus 7 before and 7 after it = 15 consecutive readings across 14 channels. So the input is a small grid of 14 x 15 numbers.

```
Time →  t-7  t-6  t-5  t-4  t-3  t-2  t-1   t   t+1  t+2  t+3  t+4  t+5  t+6  t+7
AF3:   [4329, 4325, 4330, 4328, 4331, 4327, 4326, 4329, 4330, 4332, 4328, 4325, 4330, 4329, 4331]
F7:    [4009, 4005, 4012, 4008, 4010, 4007, 4006, 4009, 4011, 4013, 4008, 4005, 4010, 4009, 4012]
...14 channels...
O2:    [4166, 4172, 4168, 4170, 4165, 4171, 4169, 4167, 4173, 4170, 4168, 4172, 4166, 4171, 4169]
```

**Conv1d (Convolution):**
- A small "sliding window" (kernel_size=3) slides across the 15 time steps
- At each position, it computes a weighted sum — looking for specific patterns
- Layer 1 has 64 different filters, each looking for a different pattern
- Layer 2 has 128 filters looking for combinations of Layer 1's patterns
- This is how the CNN automatically learns what brain patterns indicate "eyes closed"

**BatchNorm:** Normalizes the values between layers to prevent numbers from getting too big or too small during training.

**ELU (Activation):** Introduces non-linearity — without this, stacking layers would be useless because multiplying matrices is still linear. ELU allows the network to learn complex curved decision boundaries.

**AdaptiveAvgPool1d(1):** Takes the average across all 15 time positions, compressing each feature map to a single number. Now we have 128 numbers summarizing the patterns found.

**Linear + Dropout:** Standard dense layers that make the final decision. Dropout randomly turns off 30% of neurons during training to prevent overfitting (memorizing the training data instead of learning general patterns).

**Training the CNN:**
```python
criterion = nn.BCEWithLogitsLoss()  # Binary cross-entropy loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
```

- **BCEWithLogitsLoss:** The loss function for binary classification. It measures how wrong the prediction is. The model tries to minimize this number.
- **Adam optimizer:** Adjusts the model's weights to reduce the loss. Adam is smart — it adapts the learning rate for each weight individually.
- **ReduceLROnPlateau:** If the model stops improving for 5 epochs, cut the learning rate in half. This helps the model fine-tune.
- **Early stopping (patience=15):** If validation F1 doesn't improve for 15 epochs, stop training. Prevents overfitting.

**Result: 94.3% accuracy, 93.3% F1, 0.20ms latency**

### How we evaluate the models

```python
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

accuracy   = correct predictions / total predictions
precision  = true positives / (true positives + false positives)
recall     = true positives / (true positives + false negatives)
f1         = 2 * (precision * recall) / (precision + recall)
roc_auc    = area under the ROC curve (0.5 = random, 1.0 = perfect)
```

**In simple terms:**
- **Accuracy:** Overall, what percentage did we get right?
- **Precision:** When we predicted "closed", how often were we correct?
- **Recall:** Of all actual "closed" samples, how many did we catch?
- **F1 Score:** The balance between precision and recall (important when classes might be unbalanced)
- **ROC-AUC:** How well can the model distinguish between open and closed across all possible thresholds?

**Confusion Matrix:**
```
                 Predicted Open    Predicted Closed
Actual Open      True Negative     False Positive    (wrongly said closed)
Actual Closed    False Negative    True Positive     (correctly said closed)
```

### Inference Latency
We measure how long it takes the model to classify ONE sample:
- SVM: 0.28ms
- RF: 37.2ms
- CNN: 0.20ms

The requirement is <50ms for real-time use. All three pass, but CNN is fastest.

---

## Step 5: Blink Event Detector (blink_detector.py)

### What it does
The classifier outputs a continuous stream of 0s and 1s (open/closed). The blink detector groups these into meaningful **events** based on duration.

### The logic

```python
class BlinkDetector:
    def feed(self, prediction, timestamp_ms):
        # Track state transitions
        if prediction changed from 1→0:  # eyes just opened (blink ended)
            duration = current_time - when_eyes_closed
            event = classify_by_duration(duration)

        if prediction changed from 0→1:  # eyes just closed (blink starting)
            open_gap = current_time - when_eyes_opened
            if open_gap > 800ms:
                emit LETTER_SEPARATOR
```

### Duration classification

```
Duration of eye closure         →  Event generated
─────────────────────────────────────────────────
< 150ms                         →  IGNORED (noise/involuntary micro-blink)
150ms - 400ms                   →  DOT (Morse ".")
400ms - 1000ms                  →  DASH (Morse "-")
1500ms - 3000ms                 →  WORD_SEPARATOR (space between words)
> 3000ms                        →  CLEAR (erase all text)

Open gap > 800ms between blinks →  LETTER_SEPARATOR (end of a letter)
```

### Debouncing
```python
if duration < self.thresholds.debounce_ms:  # 50ms
    return  # ignore — too short to be real
```

The classifier isn't perfect. Sometimes it briefly flickers between open/closed for just a few milliseconds. Debouncing ignores any state change shorter than 50ms — these are definitely noise, not real blinks.

### Configurable thresholds
```python
@dataclass
class BlinkThresholds:
    min_blink_ms: float = 150.0
    short_max_ms: float = 400.0
    long_max_ms: float = 1000.0
    word_sep_ms: float = 1500.0
    clear_ms: float = 3000.0
    letter_gap_ms: float = 800.0
    debounce_ms: float = 50.0
```

Different people blink at different speeds. These thresholds are configurable through the web dashboard sidebar so each user can adjust them to their natural blink speed.

### Example
```
AI predictions over time:
00000000001111111111111111000000000000000001111111111...111111111111111111...000000
|--open--||---closed 200ms---|---open short---|---closed 600ms---|---open long >800ms---|

Events emitted: DOT                           DASH               LETTER_SEP
```

---

## Step 6: Morse Code Decoder (morse_decoder.py)

### The Morse code table
```python
MORSE_TABLE = {
    '.-':     'A',    '-...':   'B',    '-.-.':   'C',    '-..':    'D',
    '.':      'E',    '..-.':   'F',    '--.':    'G',    '....':   'H',
    '..':     'I',    '.---':   'J',    '-.-':    'K',    '.-..':   'L',
    '--':     'M',    '-.':     'N',    '---':    'O',    '.--.':   'P',
    '--.-':   'Q',    '.-.':    'R',    '...':    'S',    '-':      'T',
    '..-':    'U',    '...-':   'V',    '.--':    'W',    '-..-':   'X',
    '-.--':   'Y',    '--..':   'Z',
    '-----':  '0',    '.----':  '1',    '..---':  '2',    # ... etc
}
```

### How decoding works

```python
class MorseDecoder:
    buffer = ''        # accumulates dots and dashes
    decoded_text = ''  # the full output text

    def feed(self, event):
        if event == DOT:
            buffer += '.'

        elif event == DASH:
            buffer += '-'

        elif event == LETTER_SEP:
            char = MORSE_TABLE.get(buffer, '?')  # look up the letter
            decoded_text += char
            buffer = ''  # reset for next letter

        elif event == WORD_SEP:
            decoded_text += ' '  # add a space

        elif event == CLEAR:
            decoded_text = ''  # erase everything
            buffer = ''
```

### Example: Spelling "HI"

```
User blinks:
  quick quick quick quick [pause] quick quick [long pause]
  .     .     .     .     SEP     .     .     SEP

Buffer progression:
  "."  →  ".."  →  "..."  →  "...."  →  look up "....' = H  →  reset
  "."  →  ".."  →  look up ".." = I  →  reset

decoded_text = "HI"
```

### Special commands

**Backspace (8 rapid dots):**
```python
BACKSPACE_SEQUENCE = '........'  # 8 dots

def _decode_buffer(self):
    if code == BACKSPACE_SEQUENCE:
        decoded_text = decoded_text[:-1]  # remove last character
```
If the user blinks rapidly 8 times and then pauses, it's treated as "delete last character".

**Unknown sequences:**
If the user blinks a pattern that doesn't match any Morse code (like 6 dots `......`), the system shows `?` and continues. It doesn't crash or get stuck.

---

## Summary of Phase 1

At the end of this half, we have:

| Component | File | What it does |
|-----------|------|-------------|
| Data loader | `ucimlrepo` | Downloads 14,980 EEG samples with labels |
| EDA | `notebooks/exploration.ipynb` | Visualizations and data analysis |
| Preprocessor | `src/preprocessing.py` | Filters, normalizes, and windows EEG data |
| Feature extractor | `src/feature_extraction.py` | Computes 168 features per window |
| Classifier | `src/classifier.py` | Three trained AI models (SVM, RF, CNN) |
| Blink detector | `src/blink_detector.py` | Converts open/closed stream to DOT/DASH events |
| Morse decoder | `src/morse_decoder.py` | Converts events to text characters |

These components are **independent and tested** — each one can work on its own. Phase 2 connects them all together and adds the user interface.
