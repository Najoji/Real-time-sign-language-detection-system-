import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_PATH = "gesture_data.npz"
MODEL_PATH = "model.pkl"

def main():
    if not os.path.exists(DATA_PATH):
        print(f"No data file {DATA_PATH} found. Capture samples in sign.py first.")
        return

    data = np.load(DATA_PATH, allow_pickle=True)
    X = np.array(data["X"])
    y = np.array(data["y"], dtype=object)

    print(f"Loaded {len(X)} samples, {len(set(y))} labels")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))

    joblib.dump(clf, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
