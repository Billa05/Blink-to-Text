# Phase 2 (Second 50%) — TTS, Pipeline, Web Dashboard, Evaluation & Testing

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
        │
        ▼
┌──── Normalize ─────┐   Uses the saved StandardScaler from training
│  scaler.transform() │   Transforms raw values to mean=0, std=1
└────────┬────────────┘
         │
         ▼
┌──── Classify ──────┐   SVM, RF, or CNN (user's choice)
│  model.predict()    │   Output: 0 (open) or 1 (closed)
└────────┬────────────┘
         │
         ▼
┌──── Blink Detect ──┐   Measures duration of each eye closure
│  detector.feed()    │   Output: DOT, DASH, LETTER_SEP, WORD_SEP, or CLEAR
└────────┬────────────┘
         │
         ▼
┌──── Morse Decode ──┐   Looks up dots/dashes in Morse table
│  decoder.feed()     │   Output: text character
└────────┬────────────┘
         │
         ▼
┌──── TTS ───────────┐   Speaks completed words
│  tts.speak_word()   │
└────────────────────┘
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
The simple beginner-friendly explanation of the whole project.

### explanation_phase1.md and explanation_phase2.md
These files — detailed technical breakdown split into two halves for presentation.

---

## Summary of Phase 2

| Component | File | What it does |
|-----------|------|-------------|
| Text-to-Speech | `src/text_to_speech.py` | Speaks decoded words using pyttsx3 (offline) |
| Pipeline | `src/pipeline.py` | Chains all components together, handles real-time simulation |
| Web Dashboard | `src/app.py` | Streamlit app with 4 tabs (processing, manual, demo, evaluation) |
| Evaluation | Part of `src/app.py` | Confusion matrices, ROC curves, comparison table |
| Blink Tests | `tests/test_blink_detector.py` | 10 tests verifying blink detection |
| Morse Tests | `tests/test_morse_decoder.py` | 16 tests verifying Morse decoding |
| Documentation | `README.md`, `explanation*.md` | Full project documentation |

---

## Complete Project File Structure

```
eeg-blink-to-text/
├── data/                           # Data directory
├── models/                         # Trained models (auto-generated)
│   ├── svm_model.pkl               # SVM classifier (941 KB)
│   ├── rf_model.pkl                # Random Forest (48 MB)
│   ├── cnn_model.pt                # CNN weights (149 KB)
│   └── scaler.pkl                  # StandardScaler (1 KB)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Phase 1: Filters, normalization, windowing
│   ├── feature_extraction.py       # Phase 1: Time & frequency features
│   ├── classifier.py               # Phase 1: SVM, RF, CNN training
│   ├── blink_detector.py           # Phase 1: Duration-based event detection
│   ├── morse_decoder.py            # Phase 1: Morse code → text
│   ├── text_to_speech.py           # Phase 2: pyttsx3 speech engine
│   ├── pipeline.py                 # Phase 2: End-to-end chain
│   └── app.py                      # Phase 2: Streamlit dashboard
├── notebooks/
│   └── exploration.ipynb           # Phase 1: EDA visualizations
├── tests/
│   ├── __init__.py
│   ├── test_blink_detector.py      # Phase 2: 10 blink detector tests
│   └── test_morse_decoder.py       # Phase 2: 16 morse decoder tests
├── venv/                           # Python virtual environment
├── requirements.txt                # All package dependencies
├── README.md                       # Full project documentation
├── explanation.md                  # Simple beginner explanation
├── explanation_phase1.md           # Phase 1 technical details
└── explanation_phase2.md           # Phase 2 technical details (this file)
```
