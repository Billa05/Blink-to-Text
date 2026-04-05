"""
BCI Paradigm Comparison Module

Compares the blink-Morse system (eye state detection + Morse encoding)
against the imagined speech system (direct character classification)
using Information Transfer Rate (ITR) and other BCI metrics.
"""

import numpy as np
from typing import Dict, Any


# ── Information Transfer Rate ────────────────────────────────────────────────

def compute_itr(n_classes: int, accuracy: float, trial_time_sec: float) -> float:
    """Compute Information Transfer Rate in bits/min.

    Standard BCI metric: ITR = (log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1))) * (60/T)

    Args:
        n_classes: number of possible choices
        accuracy: classification accuracy (0 to 1)
        trial_time_sec: time per decision in seconds

    Returns:
        ITR in bits/minute
    """
    if accuracy <= 0 or accuracy >= 1:
        accuracy = np.clip(accuracy, 0.001, 0.999)

    n = n_classes
    p = accuracy
    log2 = np.log2

    bits_per_trial = log2(n) + p * log2(p) + (1 - p) * log2((1 - p) / (n - 1))
    trials_per_min = 60.0 / trial_time_sec

    return max(0.0, bits_per_trial * trials_per_min)


def compute_chars_per_minute(accuracy: float, trial_time_sec: float) -> float:
    """Effective characters per minute accounting for errors."""
    return accuracy * (60.0 / trial_time_sec)


# ── Blink-Morse Metrics ─────────────────────────────────────────────────────

def blink_morse_metrics(eye_state_accuracy: float = 0.943) -> Dict[str, Any]:
    """Compute theoretical performance metrics for the blink-Morse system.

    Assumptions based on Morse code timing:
    - Average letter in Morse: ~4 blink events (dots/dashes)
    - Average blink event: ~400ms (mix of dots and dashes)
    - Letter separator: ~800ms open gap
    - Total per letter: ~2.4 seconds average
    - The system has 26+10+punctuation possible outputs
    """
    n_classes = 26  # Full alphabet
    avg_blinks_per_letter = 4.0
    avg_blink_duration_ms = 400.0
    letter_gap_ms = 800.0
    time_per_letter_sec = (avg_blinks_per_letter * avg_blink_duration_ms + letter_gap_ms) / 1000.0

    # Morse decoding is deterministic given correct blink detection
    # Error rate comes from: eye state misclassification -> wrong blink duration -> wrong symbol
    # Estimate: ~85% of letters decoded correctly given eye-state accuracy
    morse_letter_accuracy = eye_state_accuracy ** avg_blinks_per_letter

    itr = compute_itr(n_classes, morse_letter_accuracy, time_per_letter_sec)
    cpm = compute_chars_per_minute(morse_letter_accuracy, time_per_letter_sec)

    return {
        'system': 'Blink-Morse',
        'n_classes': n_classes,
        'eye_state_accuracy': eye_state_accuracy,
        'effective_letter_accuracy': morse_letter_accuracy,
        'time_per_letter_sec': time_per_letter_sec,
        'itr_bits_per_min': itr,
        'chars_per_min': cpm,
        'requires': 'Eye blink control only',
        'user_effort': 'High (must learn Morse code, ~2.4s per letter)',
    }


def imagined_speech_metrics(accuracy: float, n_classes: int = 10,
                            trial_time_sec: float = 12.0) -> Dict[str, Any]:
    """Compute performance metrics for the imagined speech system.

    Args:
        accuracy: classification accuracy from the trained model
        n_classes: number of character classes (10 for this dataset)
        trial_time_sec: duration of one imagination trial
    """
    itr = compute_itr(n_classes, accuracy, trial_time_sec)
    cpm = compute_chars_per_minute(accuracy, trial_time_sec)

    return {
        'system': 'Imagined Speech',
        'n_classes': n_classes,
        'classification_accuracy': accuracy,
        'time_per_letter_sec': trial_time_sec,
        'itr_bits_per_min': itr,
        'chars_per_min': cpm,
        'requires': 'Imagining specific characters',
        'user_effort': 'Low (just think the letter)',
    }


# ── Comparison Report ────────────────────────────────────────────────────────

def print_comparison(blink_results: Dict, imagined_results: Dict[str, Dict],
                     eye_state_accuracy: float = 0.943):
    """Print a formatted comparison between the two BCI paradigms."""
    blink = blink_morse_metrics(eye_state_accuracy)

    # Get best imagined speech model
    best_model = max(imagined_results.keys(),
                     key=lambda k: imagined_results[k]['accuracy'])
    best_acc = imagined_results[best_model]['accuracy']
    imagined = imagined_speech_metrics(best_acc)

    print()
    print("=" * 70)
    print(" BCI PARADIGM COMPARISON")
    print("=" * 70)
    print()

    # ── Side-by-side comparison ──
    header = f"  {'Metric':<35} {'Blink-Morse':>15} {'Imagined Speech':>15}"
    print(header)
    print("  " + "-" * 65)

    rows = [
        ('Number of classes', f"{blink['n_classes']}", f"{imagined['n_classes']}"),
        ('Chance level', f"{1/blink['n_classes']:.1%}", f"{1/imagined['n_classes']:.1%}"),
        ('Classification accuracy',
         f"{blink['effective_letter_accuracy']:.1%}",
         f"{imagined['classification_accuracy']:.1%}"),
        ('Time per character (sec)',
         f"{blink['time_per_letter_sec']:.1f}",
         f"{imagined['time_per_letter_sec']:.1f}"),
        ('ITR (bits/min)',
         f"{blink['itr_bits_per_min']:.2f}",
         f"{imagined['itr_bits_per_min']:.2f}"),
        ('Effective chars/min',
         f"{blink['chars_per_min']:.1f}",
         f"{imagined['chars_per_min']:.1f}"),
        ('User effort', blink['user_effort'][:15], imagined['user_effort'][:15]),
    ]

    for label, v1, v2 in rows:
        print(f"  {label:<35} {v1:>15} {v2:>15}")

    print()
    print("  " + "-" * 65)

    # ── Per-model imagined speech results ──
    print()
    print("  Imagined Speech — All Models:")
    print(f"    {'Model':>5} | {'Accuracy':>8} | {'F1':>8} | {'vs Chance':>10}")
    print("    " + "-" * 40)
    chance = 1.0 / imagined['n_classes']
    for name in ['svm', 'rf', 'cnn']:
        if name in imagined_results:
            m = imagined_results[name]
            above_chance = m['accuracy'] - chance
            print(f"    {name.upper():>5} | {m['accuracy']:>8.4f} | {m['f1']:>8.4f} | "
                  f"{above_chance:>+9.1%}")

    # ── Key insights ──
    print()
    print("  KEY INSIGHTS:")
    print(f"    - Blink-Morse achieves {blink['effective_letter_accuracy']:.1%} effective "
          f"accuracy on {blink['n_classes']} classes")
    print(f"    - Imagined Speech achieves {best_acc:.1%} on {imagined['n_classes']} classes "
          f"(chance = {chance:.1%})")

    if blink['itr_bits_per_min'] > imagined['itr_bits_per_min']:
        ratio = blink['itr_bits_per_min'] / max(imagined['itr_bits_per_min'], 0.001)
        print(f"    - Blink-Morse ITR is {ratio:.1f}x higher despite being slower per letter")
        print(f"    - This is because reliability matters more than speed for communication")
    else:
        print(f"    - Imagined Speech has higher ITR due to faster trial time")

    print(f"    - Imagined Speech is still a research challenge "
          f"(state-of-the-art: ~20-50% for 10+ classes)")
    print()

    return {'blink_morse': blink, 'imagined_speech': imagined}
