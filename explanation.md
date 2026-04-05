# EEG Blink-to-Text — Complete Project Explanation

---

## What is EEG?

EEG stands for **Electroencephalography**. It's a machine that reads your **brain's electrical signals** through small sensors placed on your scalp. Think of it like a microphone, but instead of picking up sound, it picks up tiny electrical waves from your brain.

When you blink (close your eyes), your brain produces a **different electrical pattern** compared to when your eyes are open. The EEG machine can detect this difference.

---

## What are we building and why?

Imagine a person with **ALS or locked-in syndrome** — they can't move their hands, can't speak, can't type. But they **can still blink**.

We're building a system that lets them **communicate by blinking in patterns** — like Morse code:
- **Quick blink** = DOT (.)
- **Slow blink** = DASH (-)
- Dots and dashes combine into letters (e.g., `.-` = A, `...` = S)

So the person blinks in a pattern, and our software converts those blinks into text on screen.

---

## We DON'T have the hardware — here's what we do instead

**In real life, the flow would be:**
```
Person blinks -> EEG machine on their head -> sends brain signals to computer
  -> our software reads the signals -> detects blinks -> converts to text
```

**But we don't have an EEG machine.** They cost thousands of dollars.

**So what do we use instead?** A dataset. A researcher named Oliver Roesler once wore an actual EEG headset (Emotiv EPOC, 14 sensors), blinked his eyes open and closed for about 2 minutes, and **recorded all the brain signals** along with labels marking when his eyes were open (0) and closed (1). He published this data publicly.

We downloaded that dataset (14,980 data points) and use it to:
1. **Train our AI** to learn the difference between "eyes open" brain signals and "eyes closed" brain signals
2. **Simulate** as if a real person is wearing the EEG headset right now

---

## What does our software actually do? Step by step:

### Step 1 — Train the AI (done once)

We show the AI thousands of examples:
- "Here's what brain signals look like when eyes are OPEN"
- "Here's what brain signals look like when eyes are CLOSED"

The AI learns the patterns. We trained 3 different AIs:
- SVM (a math-based classifier) — 77.5% accurate
- Random Forest (uses many decision trees) — 87.7% accurate
- **1D-CNN (a neural network) — 94.3% accurate** (best one)

### Step 2 — Feed brain signals one by one

We take the recorded dataset and feed it to our trained AI **one sample at a time**, pretending it's coming live from an EEG machine. For each sample, the AI says "OPEN" or "CLOSED".

### Step 3 — Measure blink duration

The blink detector watches the AI's output:
- If it says CLOSED for 200ms then OPEN -> that was a **quick blink** -> DOT
- If it says CLOSED for 600ms then OPEN -> that was a **slow blink** -> DASH
- If it says CLOSED for 2 seconds -> that's a **word space**
- Very tiny blinks (<150ms) -> **ignored** (probably just noise, not intentional)

### Step 4 — Convert to text using Morse code

The dots and dashes accumulate:
```
.-   -> A
-... -> B
.... -> H
.    -> E
```

When there's a pause between blinks, the system looks up what letter those dots/dashes form and adds it to the text.

### Step 5 — Speak the text

Using pyttsx3 (a text-to-speech library), the computer reads the decoded words out loud.

---

## To summarize in one sentence

We built software that **can read brain wave data from an EEG machine and convert blink patterns into text**, but since we don't own an EEG machine, we use a pre-recorded dataset to simulate it and also provide manual buttons for testing.

If someone connected a real Emotiv EPOC headset to this software, it could work as an actual communication device for paralyzed patients.

---

---

# Phase 1 — Data, AI Training, Blink Detection & Morse Decoding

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

    # 3. Assign: first 70% of blocks -> training
    #           next 15% -> validation
    #           last 15% -> testing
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
            # Layer 1: 14 channels -> 64 feature maps
            nn.Conv1d(14, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ELU(),

            # Layer 2: 64 -> 128 feature maps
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
Time ->  t-7  t-6  t-5  t-4  t-3  t-2  t-1   t   t+1  t+2  t+3  t+4  t+5  t+6  t+7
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
        if prediction changed from 1->0:  # eyes just opened (blink ended)
            duration = current_time - when_eyes_closed
            event = classify_by_duration(duration)

        if prediction changed from 0->1:  # eyes just closed (blink starting)
            open_gap = current_time - when_eyes_opened
            if open_gap > 800ms:
                emit LETTER_SEPARATOR
```

### Duration classification

```
Duration of eye closure         ->  Event generated
------------------------------------------------------
< 150ms                         ->  IGNORED (noise/involuntary micro-blink)
150ms - 400ms                   ->  DOT (Morse ".")
400ms - 1000ms                  ->  DASH (Morse "-")
1500ms - 3000ms                 ->  WORD_SEPARATOR (space between words)
> 3000ms                        ->  CLEAR (erase all text)

Open gap > 800ms between blinks ->  LETTER_SEPARATOR (end of a letter)
```

### Debouncing
```python
if duration < self.thresholds.debounce_ms:  # 50ms
    return  # ignore -- too short to be real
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
  "."  ->  ".."  ->  "..."  ->  "...."  ->  look up "...." = H  ->  reset
  "."  ->  ".."  ->  look up ".." = I  ->  reset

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

## What problems we faced while building this

### Problem 1: Too few training samples
We initially used 1-second windows (128 samples each) with 50% overlap, which gave us only 233 windows. That's not enough for any AI to learn. We fixed this by switching to a sample-level approach (each of the 14,980 samples is a training example).

### Problem 2: Non-stationary EEG data
When we split the data by time (first 70% for training, last 15% for testing), the AI scored terribly (~12% accuracy). Why? Because the end of the recording was 92% eyes-open — the brain's signals changed over the 2-minute recording. We fixed this using **block-shuffled splitting** — cutting the data into small blocks of 10 samples, shuffling them, then distributing to train/val/test.

### Problem 3: Over-filtering the data
We applied bandpass and notch filters (standard EEG preprocessing) but the Emotiv EPOC headset already outputs pre-processed values. Our filtering was **destroying the useful information**. Removing the filters and just normalizing the data improved RF from 60% to 87.7%.

### Problem 4: CNN couldn't learn on shuffled windows
Sliding windows with overlap, when shuffled, broke temporal patterns. We solved this with a **context-window approach** — for each sample, take 7 samples before and after it (15-sample context), giving the CNN local temporal information while keeping each prediction tied to a single labeled sample.

---

---

# Phase 2 — TTS, Pipeline, Web Dashboard, Evaluation & Testing

This covers the **body and face** of the project — connecting everything together, building the user interface, adding speech output, evaluating performance, and writing tests.

---

## What's in this half?

```
Step 7: Text-to-Speech (speak decoded text aloud)
Step 8: Pipeline Integration (chain everything end-to-end)
Step 9: Streamlit Web Dashboard (interactive UI)
Step 10: Evaluation & Metrics Dashboard (charts and comparisons)
Step 11: Unit Tests (verify everything works correctly)
Step 12: Documentation (README and explanation files)
```

---

## Step 7: Text-to-Speech (text_to_speech.py)

### What we're doing
Once text is decoded from blink patterns, we want the computer to **speak it aloud**. This is crucial for the real use case — a paralyzed person's caretaker might not be looking at the screen, so audio output helps.

### The library: pyttsx3
We use `pyttsx3` — an **offline** text-to-speech engine. It doesn't need internet, which is important for medical/assistive devices that might not always be connected.

### The code
```python
import pyttsx3
import threading

class TTSEngine:
    def __init__(self, rate=150):
        self._rate = rate      # words per minute (configurable 50-300)
        self._enabled = True

    def speak(self, text):
        # Run in a separate thread so it doesn't freeze the UI
        thread = threading.Thread(target=self._speak_blocking, args=(text,))
        thread.start()

    def _speak_blocking(self, text):
        engine = pyttsx3.init()
        engine.setProperty('rate', self._rate)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
```

### Why threading?

Speech takes time — saying "HELLO" takes about 1 second. If we called `engine.say()` directly, the entire program would **freeze** for that 1 second — no UI updates, no more blink detection, nothing.

By running speech in a **background thread** (a parallel execution path), the main program continues processing blinks while the speech happens simultaneously.

```
Main thread:    [processing blinks] [processing blinks] [processing blinks]
Speech thread:  [saying "HELLO"]    [done]
```

### When does it speak?
- After every **WORD_SEP** event (when a space is added), it speaks the last completed word
- There's also an option to speak the full accumulated sentence on demand

---

## Step 8: Pipeline Integration (pipeline.py)

### What this does
This is the **glue** that connects all the individual components into one smooth flow.

### The complete chain
```
Raw EEG sample (14 numbers)
        |
        v
+---- Normalize -----+   Uses the saved StandardScaler from training
|  scaler.transform() |   Transforms raw values to mean=0, std=1
+--------+-----------+
         |
         v
+---- Classify ------+   SVM, RF, or CNN (user's choice)
|  model.predict()    |   Output: 0 (open) or 1 (closed)
+--------+-----------+
         |
         v
+---- Blink Detect --+   Measures duration of each eye closure
|  detector.feed()    |   Output: DOT, DASH, LETTER_SEP, WORD_SEP, or CLEAR
+--------+-----------+
         |
         v
+---- Morse Decode --+   Looks up dots/dashes in Morse table
|  decoder.feed()     |   Output: text character
+--------+-----------+
         |
         v
+---- TTS -----------+   Speaks completed words
|  tts.speak_word()   |
+--------------------+
```

### The PipelineConfig
```python
@dataclass
class PipelineConfig:
    model_type: str = 'rf'           # which classifier to use
    sampling_rate: float = 128.0     # EEG sampling rate
    realtime: bool = False           # simulate real-time pacing?
    speed_factor: float = 1.0        # playback speed multiplier
    tts_enabled: bool = False        # enable speech?
    tts_rate: int = 150              # speech speed
    blink_thresholds: BlinkThresholds  # all the duration thresholds
    cnn_context: int = 7             # context window radius for CNN
```

### The PipelineState
```python
@dataclass
class PipelineState:
    sample_index: int = 0          # which sample we're at
    timestamp_ms: float = 0.0      # current time
    eye_state: int = 0             # 0=open, 1=closed (current)
    current_event: str = None      # last blink event (DOT/DASH/etc)
    morse_buffer: str = ''         # dots/dashes accumulating
    decoded_text: str = ''         # full decoded text so far
    events_log: list = []          # history of all events
```

This state object is what the UI reads to display everything. It's updated at every sample.

### How the pipeline runs

```python
class BCIPipeline:
    def run(self, eeg_data):
        normalized = self.scaler.transform(eeg_data)

        for i in range(n_samples):
            # 1. Classify this sample
            if model_type == 'cnn':
                # CNN needs surrounding context
                window = normalized[i-7 : i+8].T   # 15 samples, transposed
                prediction = self.predict_with_context(window)
            else:
                # SVM/RF classify single sample
                prediction = self.model.predict(normalized[i])

            # 2. Feed to blink detector
            events = self.blink_detector.feed(prediction, timestamp)

            # 3. Feed events to morse decoder
            for event in events:
                self.morse_decoder.feed(event)

            # 4. Speak if word completed
            if WORD_SEP in events and tts_enabled:
                self.tts.speak_word(last_word)

            # 5. Update state and yield to UI
            state.eye_state = prediction
            state.decoded_text = self.morse_decoder.text
            yield state
```

The `yield` keyword makes this a **generator** — it produces one state at a time. The UI calls this in a loop and updates the display after each state.

### CNN context handling
```python
if model_type == 'cnn':
    if i < 7 or i >= n_samples - 7:
        prediction = previous_state  # not enough context at edges
    else:
        window = normalized[i-7 : i+8].T  # shape: (14, 15)
        prediction = self.predict_with_context(window)
```

The CNN needs 7 samples before and after the current one. At the very beginning and end of the recording, there aren't enough surrounding samples, so we use the previous prediction.

### Demo mode
```python
def run_demo(self, text="HELLO"):
    events = self.morse_decoder.get_morse_for_text(text)
    for event in events:
        self.morse_decoder.feed(event)
    return state
```

This bypasses the classifier entirely — it directly generates the Morse code events for any text you type, then decodes them. Useful for demonstrating that the decoder works correctly without needing EEG data.

---

## Step 9: Streamlit Web Dashboard (app.py)

### What is Streamlit?
Streamlit is a Python library that turns Python scripts into web applications. You write normal Python, and Streamlit creates buttons, sliders, charts, and text areas automatically. No HTML/CSS/JavaScript needed.

### Running the app
```bash
streamlit run src/app.py
```
This opens a browser at `http://localhost:8501` with the full dashboard.

### The 4 tabs

#### Tab 1: EEG Processing (main mode)

**Top section — EEG Signal Visualization:**
```python
fig = make_subplots(rows=n_channels, cols=1)  # one row per channel
for ch in selected_channels:
    fig.add_trace(go.Scatter(x=time, y=eeg_data[:, ch]))
    # Shade closed-eye regions in red
    for start, end in closed_segments:
        fig.add_vrect(x0=start, x1=end, fillcolor="red", opacity=0.1)
```
This creates a scrolling waveform plot using Plotly. By default it shows O1 and O2 (the occipital channels most relevant to eye state). Red shading marks where eyes were closed.

**Middle section — Status indicators:**
```python
if prediction == 1:
    st.markdown('<div style="background:#e74c3c;...">EYES CLOSED</div>')
else:
    st.markdown('<div style="background:#2ecc71;...">EYES OPEN</div>')
```
A big green box (EYES OPEN) or red box (EYES CLOSED) that changes in real-time as the classifier processes each sample.

**Bottom section — Decoded text:**
```python
st.markdown(f'<div style="font-size:28px;">{decoded_text}</div>')
```
Large text display showing the accumulated decoded message.

**Processing loop:**
```python
for i in range(0, total_samples, chunk_size):
    # Classify chunk of samples
    for j in range(i, end_i):
        pred = pipeline.predict_sample(normalized[j])
        events = blink_detector.feed(pred, timestamp)
        for ev in events:
            morse_decoder.feed(ev)

    # Update all UI elements
    eye_state_placeholder.markdown(...)
    eeg_plot_placeholder.plotly_chart(...)
    text_placeholder.markdown(...)
    progress_placeholder.progress(current / total)

    time.sleep(0.05)  # 50ms between UI updates
```

Streamlit uses **placeholder** elements — you create them once, then update their content in a loop. The `time.sleep(0.05)` prevents the UI from updating too fast (20 updates per second is smooth enough).

#### Tab 2: Manual Input

```python
cols = st.columns(6)
if cols[0].button("DOT (.)"):
    decoder.feed(BlinkEvent.DOT)
if cols[1].button("DASH (-)"):
    decoder.feed(BlinkEvent.DASH)
if cols[2].button("Letter Sep"):
    decoder.feed(BlinkEvent.LETTER_SEP)
# ... etc
```

Six buttons in a row. Click them to manually enter Morse code and watch it decode. This is the "no EEG hardware" testing mode. Uses `st.session_state` to remember the decoder state between button clicks (Streamlit reruns the entire script on every interaction, so we need session state to persist data).

#### Tab 3: Demo

```python
demo_text = st.text_input("Text to spell:", value="HELLO")
if st.button("Run Demo"):
    state = pipeline.run_demo(demo_text.upper())
    st.success(f"Decoded: {state.decoded_text}")
```

Type any text, click Run, instantly see the result. Uses `run_demo()` which bypasses the classifier.

#### Tab 4: Evaluation (see Step 10)

### Sidebar

```python
def render_sidebar():
    model_type = st.sidebar.selectbox("Classifier Model", ['rf', 'svm', 'cnn'])

    min_blink = st.sidebar.slider("Min blink duration", 50, 300, 150)
    short_max = st.sidebar.slider("Short blink max (DOT)", 200, 600, 400)
    # ... more sliders ...

    speed = st.sidebar.slider("Speed multiplier", 1, 50, 10)

    with st.sidebar.expander("Show Morse Table"):
        for char, code in CHAR_TO_MORSE.items():
            st.text(f"{char} : {code}")
```

The sidebar contains:
- **Model dropdown** — Switch between SVM, RF, and CNN
- **Threshold sliders** — Adjust all blink duration thresholds
- **Speed slider** — Control how fast the simulation runs
- **Morse reference chart** — Expandable table showing all Morse codes

### Caching

```python
@st.cache_data
def load_eeg_data():
    eeg = fetch_ucirepo(id=264)
    return eeg.data.features.values, eeg.data.targets.values.ravel()
```

`@st.cache_data` means: "Run this function ONCE, save the result, and return the saved result on every future call." Without this, the dataset would be downloaded from the internet every time you click a button (because Streamlit reruns the whole script on each interaction).

---

## Step 10: Evaluation & Metrics Dashboard

### What it shows

When you click "Run Full Evaluation" on the Evaluation tab, it:

1. **Trains all 3 models** from scratch (SVM, RF, CNN)
2. **Evaluates each** on the test set
3. **Displays results** in three formats:

**a) Comparison Table:**
```
| Model         | Accuracy | Precision | Recall | F1    | ROC-AUC |
|---------------|----------|-----------|--------|-------|---------|
| SVM           | 0.7748   | ...       | ...    | 0.7063| 0.8430  |
| Random Forest | 0.8770   | ...       | ...    | 0.8513| 0.9457  |
| 1D-CNN        | 0.9430   | ...       | ...    | 0.9325| 0.9744  |
```

**b) Confusion Matrices (3 side-by-side heatmaps):**
```python
fig = go.Figure(data=go.Heatmap(
    z=confusion_matrix,
    x=['Pred Open', 'Pred Closed'],
    y=['True Open', 'True Closed'],
    text=confusion_matrix,
    colorscale='Blues'
))
```
Visual grid showing how many samples each model got right vs. wrong, for both classes.

**c) ROC Curves (overlaid):**
```python
from sklearn.metrics import roc_curve

for model_name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{model_name} (AUC={auc})"))
```

ROC (Receiver Operating Characteristic) curve plots the **true positive rate** vs **false positive rate** at every possible classification threshold. A perfect model hugs the top-left corner. The area under this curve (AUC) summarizes performance — 0.5 = random guessing, 1.0 = perfect.

All three curves are plotted on the same chart so you can visually compare models.

---

## Step 11: Unit Tests

### What are unit tests?
Tests are small programs that verify each component works correctly. They run automatically and tell you if anything is broken.

### File: tests/test_blink_detector.py (10 tests)

```python
def test_dot_detection(self):
    """A 200ms closure should produce a DOT."""
    det = BlinkDetector()
    seq = [0]*64 + [1]*26 + [0]*64   # open, closed 200ms, open
    events = det.feed_sequence(seq)
    assert events == [BlinkEvent.DOT]   # must be exactly one DOT

def test_noise_rejection(self):
    """A <150ms closure should be ignored."""
    det = BlinkDetector()
    seq = [0]*64 + [1]*10 + [0]*64   # closed only 78ms
    events = det.feed_sequence(seq)
    assert events == []   # nothing should be detected
```

Each test creates a specific scenario, runs it, and checks if the output matches expectations. Tests cover:
- DOT detection (200ms closure)
- DASH detection (600ms closure)
- WORD_SEP detection (2000ms closure)
- CLEAR detection (3500ms closure)
- Noise rejection (<150ms ignored)
- Letter separator (>800ms open gap)
- DOT-DASH sequence (no false separator)
- Custom thresholds
- Reset functionality
- Timestamps in events

### File: tests/test_morse_decoder.py (16 tests)

```python
def test_hello(self):
    """Decode 'HELLO' from events."""
    dec = MorseDecoder()
    events = dec.get_morse_for_text('HELLO')
    result = dec.feed_events(events)
    assert result == 'HELLO'

def test_backspace(self):
    """8 dots should delete last character."""
    dec = MorseDecoder()
    # Type 'AB', then backspace, then 'C'
    # ... feed events ...
    assert dec.text == 'AC'  # B was deleted

def test_all_letters(self):
    """Every letter A-Z should round-trip correctly."""
    for char in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        dec = MorseDecoder()
        events = dec.get_morse_for_text(char)
        result = dec.feed_events(events)
        assert result == char
```

Tests cover:
- Single letters (E, T)
- Full words (HELLO, SOS)
- Words with spaces (HI THERE)
- Numbers (123)
- Backspace command
- Clear command
- Unknown sequences (shows ?)
- All 26 letters individually
- All 10 digits individually
- Buffer state tracking
- History logging
- Reset functionality
- Morse table completeness

### Running the tests
```bash
source venv/bin/activate
python -m pytest tests/ -v
```

Output:
```
tests/test_blink_detector.py::test_dot_detection PASSED
tests/test_blink_detector.py::test_dash_detection PASSED
... (26 total) ...
tests/test_morse_decoder.py::test_all_digits PASSED
============================== 26 passed in 0.03s ==============================
```

All 26 tests pass in 0.03 seconds.

---

## Step 12: Documentation

### README.md
Contains:
- Project description and motivation
- Architecture diagram (text-based flow chart)
- Results table with all model metrics
- Dataset information and citation
- Installation instructions (venv, pip install)
- How to run the app (`streamlit run src/app.py`)
- Project file structure
- Key features list
- Technical details (CNN architecture, splitting strategy)
- Future work ideas

### explanation.md
This file — the complete technical breakdown of the entire project.

---

---

# Phase 3 — Imagined Speech BCI Comparison

This phase adds a second BCI paradigm — **imagined speech classification** — and compares it against the blink-Morse system to demonstrate the current state of brain-computer interface technology.

---

## What's in this phase?

```
Step 13: Load imagined speech EEG dataset
Step 14: Train classifiers on imagined character data
Step 15: Compare both BCI paradigms
```

---

## Step 13: Imagined Speech Dataset (imagined_speech.py)

### The dataset
We use **Kumar's Imagined Speech EEG Dataset** — a publicly available dataset where 23 subjects imagined 10 English characters (A, C, F, H, J, M, P, S, T, Y) while wearing the **same Emotiv EPOC headset** (14 channels, 128 Hz) used in our eye-state dataset.

### Key difference from blink detection
- **Blink detection:** Brain signals change dramatically when eyes close (alpha waves increase). Easy to detect.
- **Imagined speech:** Brain signals when thinking "A" vs thinking "C" are extremely subtle. Much harder to classify.

### Data structure
```
Imagined_speech_EEG_edf/
  Char/
    name0_A.edf    # Subject 0 imagining letter A (~12 sec)
    name0_C.edf    # Subject 0 imagining letter C (~12 sec)
    ...
    name22_Y.edf   # Subject 22 imagining letter Y (~12 sec)
```

- 230 total trials (23 subjects x 10 characters)
- Each trial is ~12 seconds of 14-channel EEG at 128 Hz (~1536 samples)
- Format: EDF (European Data Format, standard for EEG)

---

## Step 14: Classification Pipeline

### Feature extraction
For each trial, we extract the same types of features as the blink system, plus additional frequency bands:
- **Time-domain:** mean, std, min, max, kurtosis, skewness, zero-crossing rate (7 per channel)
- **Frequency-domain:** delta (0.5-4 Hz), theta (4-8 Hz), alpha (8-13 Hz), beta (13-30 Hz), gamma (30-40 Hz), total power, dominant frequency (7 per channel)
- **Total:** 196 features per window (14 features x 14 channels)

We use overlapping windows within each 12-second trial to generate more training samples.

### Subject-based splitting
Unlike the blink system (where all data comes from one person), imagined speech must be evaluated on **unseen subjects**. We train on 17 subjects and test on 6 subjects. This is the proper BCI evaluation — if the model only works on people it's seen before, it's useless as a general device.

### Models trained
Same three classifiers as the blink system:
1. **SVM (RBF kernel)** — trained on extracted features
2. **Random Forest** — trained on extracted features
3. **1D-CNN** — trained on raw preprocessed trials (14 channels x 1536 timesteps)

---

## Step 15: Paradigm Comparison (comparison.py)

### Information Transfer Rate (ITR)
The standard BCI metric that combines accuracy and speed:

```
ITR = (log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1))) * (60/T)
```

Where N = number of classes, P = accuracy, T = time per decision in seconds.

### Results

| System | Accuracy | Classes | Chance | Time/char | ITR (bits/min) | Chars/min |
|--------|----------|---------|--------|-----------|----------------|-----------|
| **Blink-Morse (CNN)** | **79.1% effective** | 26 | 3.8% | 2.4s | **74.7** | **19.8** |
| Imagined Speech (SVM) | 9.6% | 10 | 10.0% | 12.0s | ~0 | 0.5 |
| Imagined Speech (RF) | 9.6% | 10 | 10.0% | 12.0s | ~0 | 0.5 |
| Imagined Speech (CNN) | 8.3% | 10 | 10.0% | 12.0s | ~0 | 0.5 |

### Key insight
All imagined speech models perform **at or below chance level** (10%) on unseen subjects. This confirms what the research literature reports — EEG-based imagined character decoding across subjects is an unsolved problem.

The blink-Morse system, while slower (user must manually blink Morse code), achieves practical accuracy and is usable today.

### Why imagined speech fails (and blink detection works)
1. **Signal strength:** Eye blinks produce large, obvious EEG artifacts. Imagined speech produces tiny, diffuse signals.
2. **Subject variability:** Everyone's blink looks similar in EEG. Everyone's "thinking of A" looks different.
3. **Signal-to-noise ratio:** Blink signals are 10-100x stronger than imagined speech signals.
4. **Dataset size:** 230 trials total (23 per class) is very limited for training a 10-class classifier.

---

## Complete Project File Structure

```
eeg-blink-to-text/
+-- models/                         # Trained models (auto-generated)
|   +-- svm_model.pkl               # SVM eye-state classifier
|   +-- rf_model.pkl                # Random Forest eye-state classifier
|   +-- cnn_model.pt                # CNN eye-state classifier
|   +-- scaler.pkl                  # StandardScaler for eye-state
|   +-- imagined_speech/            # Imagined speech models
|       +-- svm_imagined.pkl
|       +-- rf_imagined.pkl
|       +-- cnn_imagined.pt
|       +-- scaler_imagined.pkl
+-- src/
|   +-- __init__.py
|   +-- preprocessing.py            # Phase 1: Filters, normalization, windowing
|   +-- feature_extraction.py       # Phase 1: Time & frequency features
|   +-- classifier.py               # Phase 1: SVM, RF, CNN training (eye state)
|   +-- blink_detector.py           # Phase 1: Duration-based event detection
|   +-- morse_decoder.py            # Phase 1: Morse code -> text
|   +-- text_to_speech.py           # Phase 2: pyttsx3 speech engine
|   +-- pipeline.py                 # Phase 2: End-to-end chain
|   +-- app.py                      # Phase 2: Streamlit dashboard
|   +-- imagined_speech.py          # Phase 3: Imagined speech classification
|   +-- comparison.py               # Phase 3: BCI paradigm comparison
|   +-- run_imagined_speech.py      # Phase 3: Run training + comparison
+-- Imagined_speech_EEG_edf/        # Kumar's dataset (EDF files)
|   +-- Char/                       # 10 characters x 23 subjects
|   +-- Digit/                      # 10 digits x 25 subjects
|   +-- Image/                      # 10 objects x 23 subjects
+-- notebooks/
|   +-- exploration.ipynb           # EDA visualizations
+-- tests/
|   +-- test_blink_detector.py      # 10 blink detector tests
|   +-- test_morse_decoder.py       # 16 morse decoder tests
+-- venv/                           # Python virtual environment
+-- requirements.txt                # Package dependencies
+-- README.md                       # Project documentation
+-- explanation.md                  # This file
```
