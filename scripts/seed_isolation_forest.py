"""
Fit an IsolationForest on synthetic receipt data and save to weights/isolation_forest.pkl.
Run this if you don't have real labeled receipt data yet.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from visfor.ml_registry.isolation_adapter import _synthetic_training_data

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "weights")
OUTPUT_PATH = os.path.join(WEIGHTS_DIR, "isolation_forest.pkl")


def main():
    from sklearn.ensemble import IsolationForest

    print("Generating synthetic training data (n=2000)…")
    X = _synthetic_training_data(n=2000)

    print("Fitting IsolationForest…")
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    model.fit(X)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
