"""
Run the full imagined speech classification pipeline and compare
with the blink-Morse BCI system.

Usage:
    python -m src.run_imagined_speech
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.imagined_speech import train_all_imagined_speech
from src.comparison import print_comparison


def main():
    # Train and evaluate imagined speech classifiers
    imagined_results = train_all_imagined_speech()

    # Compare with blink-Morse system (using best CNN accuracy from README)
    print_comparison(
        blink_results={},
        imagined_results=imagined_results,
        eye_state_accuracy=0.943  # 1D-CNN eye state accuracy
    )

    # Print detailed classification reports
    print()
    print("=" * 60)
    print(" DETAILED CLASSIFICATION REPORTS")
    print("=" * 60)
    for name in ['svm', 'rf', 'cnn']:
        if name in imagined_results:
            print(f"\n  {name.upper()}:")
            print(imagined_results[name]['report'])


if __name__ == '__main__':
    main()
