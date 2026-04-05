import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ucimlrepo import fetch_ucirepo
from src.classifier import train_all_models

eeg = fetch_ucirepo(id=264)
X = eeg.data.features.values
y = eeg.data.targets.values.ravel()

results = train_all_models(X, y)