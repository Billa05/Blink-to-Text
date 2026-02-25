# EEG Blink-to-Text — Explained Simply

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
Person blinks → EEG machine on their head → sends brain signals to computer
  → our software reads the signals → detects blinks → converts to text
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
- If it says CLOSED for 200ms then OPEN → that was a **quick blink** → DOT
- If it says CLOSED for 600ms then OPEN → that was a **slow blink** → DASH
- If it says CLOSED for 2 seconds → that's a **word space**
- Very tiny blinks (<150ms) → **ignored** (probably just noise, not intentional)

### Step 4 — Convert to text using Morse code

The dots and dashes accumulate:
```
.-   → A
-... → B
.... → H
.    → E
```

When there's a pause between blinks, the system looks up what letter those dots/dashes form and adds it to the text.

### Step 5 — Speak the text

Using pyttsx3 (a text-to-speech library), the computer reads the decoded words out loud.

---

## The web dashboard has 4 modes:

1. **EEG Processing** — Plays back the recorded dataset as if it's live. You see the brain wave charts scrolling, the AI saying OPEN/CLOSED, and text appearing as blinks are decoded.

2. **Manual Input** — Since we have no EEG machine, you can **click buttons yourself** (DOT, DASH, Letter Separator, Word Separator) to type Morse code manually and watch it decode into text. This is purely for testing/demo.

3. **Demo** — You type a word like "HELLO" and it instantly shows you the full encoding and decoding process.

4. **Evaluation** — Shows how accurate each AI model is with charts and numbers.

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

## To summarize in one sentence

We built software that **can read brain wave data from an EEG machine and convert blink patterns into text**, but since we don't own an EEG machine, we use a pre-recorded dataset to simulate it and also provide manual buttons for testing.

If someone connected a real Emotiv EPOC headset to this software, it could work as an actual communication device for paralyzed patients.
