import os
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import math
import time

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ASL Alphabet dictionary (A-Z)
SIGN_LANGUAGE_DICT = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "E": "E",
    "F": "F",
    "G": "G",
    "H": "H",
    "I": "I",
    "J": "J",
    "K": "K",
    "L": "L",
    "M": "M",
    "N": "N",
    "O": "O",
    "P": "P",
    "Q": "Q",
    "R": "R",
    "S": "S",
    "T": "T",
    "U": "U",
    "V": "V",
    "W": "W",
    "X": "X",
    "Y": "Y",
    "Z": "Z"
}

DATA_PATH = "gesture_data.npz"

def normalize_landmarks(landmarks):
    lm = np.array(landmarks)  # (21,2)
    wrist = lm[0]
    lm = lm - wrist
    hand_size = np.max(np.linalg.norm(lm, axis=1)) + 1e-6
    lm = lm / hand_size
    return lm.flatten()

def extract_features(landmarks):
    norm = normalize_landmarks(landmarks)
    lm_norm = norm.reshape(-1, 2)  # (21, 2) — scale-invariant coordinates
    d_index_thumb = np.linalg.norm(lm_norm[8] - lm_norm[4])
    d_index_middle = np.linalg.norm(lm_norm[8] - lm_norm[12])
    d_pinky_thumb = np.linalg.norm(lm_norm[20] - lm_norm[4])
    return np.concatenate([norm, [d_index_thumb, d_index_middle, d_pinky_thumb]])

class KNNTrainer:
    def __init__(self):
        self.X = []
        self.y = []

    def add_sample(self, feature, label):
        self.X.append(feature)
        self.y.append(label)

    def save(self, path=DATA_PATH):
        if self.X:
            X = np.stack(self.X)
            y = np.array(self.y, dtype=object)
            np.savez(path, X=X, y=y)

    def load(self, path=DATA_PATH):
        if os.path.exists(path):
            data = np.load(path, allow_pickle=True)
            self.X = [x for x in data['X']]
            self.y = [str(x) for x in data['y']]

    def predict(self, feature, k=5):
        if not self.X:
            return None, 0.0
        X = np.stack(self.X)
        dists = np.linalg.norm(X - feature, axis=1)
        idx = np.argsort(dists)[:k]
        labels = [self.y[i] for i in idx]
        counts = {}
        for lab in labels:
            counts[lab] = counts.get(lab, 0) + 1
        best = max(counts, key=counts.get)
        confidence = counts[best] / k
        return best, confidence

trainer = KNNTrainer()
trainer.load()

# Try to load an offline-trained sklearn model if available
MODEL_PATH = "model.pkl"
sklearn_model = None
try:
    if os.path.exists(MODEL_PATH):
        import joblib
        sklearn_model = joblib.load(MODEL_PATH)
        print(f"Loaded sklearn model from {MODEL_PATH}")
except Exception:
    sklearn_model = None

def main():
    global sklearn_model
    cap = cv2.VideoCapture(0)
    detected_signs = deque(maxlen=4)  # Increased buffer for better averaging
    
    ema_feature = None
    ema_alpha = 0.4
    last_captured_label = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        translation = "No hand detected"
        confidence_text = ""

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Draw hand landmarks with better visualization
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                )

                # Extract landmark coordinates
                landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]

                # Extract features and apply exponential smoothing on features
                feat = extract_features(landmarks)
                if ema_feature is None:
                    ema_feature = feat
                else:
                    ema_feature = ema_alpha * feat + (1 - ema_alpha) * ema_feature

                # Prefer sklearn model if available
                if sklearn_model is not None:
                    try:
                        probs = sklearn_model.predict_proba(ema_feature.reshape(1, -1))[0]
                        lab = sklearn_model.classes_[np.argmax(probs)]
                        ml_label, ml_conf = str(lab), float(np.max(probs))
                    except Exception:
                        ml_label, ml_conf = None, 0.0
                else:
                    ml_label, ml_conf = trainer.predict(ema_feature, k=7)

                # Choose label based on ML confidence only (no heuristic fallback)
                if ml_label and ml_conf >= 0.6:
                    chosen_label = ml_label
                    chosen_conf = ml_conf
                else:
                    chosen_label = None
                    chosen_conf = 0.0

                if chosen_label:
                    detected_signs.append(chosen_label)

                # Voting over recent frames
                if detected_signs:
                    sign_counts = {}
                    for s in detected_signs:
                        sign_counts[s] = sign_counts.get(s, 0) + 1
                    most_common = max(sign_counts, key=sign_counts.get)
                    vote_conf = sign_counts[most_common] / len(detected_signs)

                    if most_common and vote_conf > 0.6:
                        translation = SIGN_LANGUAGE_DICT.get(most_common, most_common)
                        confidence_text = f"Conf: {max(vote_conf, chosen_conf)*100:.0f}%"
                    else:
                        translation = "No confident sign detected"
                        confidence_text = ""

        # Display information
        cv2.putText(frame, f"Sign: {translation}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, confidence_text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 1)
        cv2.putText(frame, "Press 'q' to quit, 'c' capture, 's' save, 'l' load", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Sign Language Detector - Enhanced", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Capture current pose and label it
            if 'landmarks' in locals():
                feat = extract_features(landmarks)
                # --- NEW AUTO-FILL LOGIC ---
                if last_captured_label:
                    print(f"Captured! Enter label (or press Enter to reuse '{last_captured_label}'):")
                else:
                    print("Captured sample. Enter label (uppercase recommended):")

                label = input().strip()

                # If you just press Enter, it uses the last label you typed
                if not label and last_captured_label:
                    label = last_captured_label
                # ---------------------------

                if label:
                    trainer.add_sample(feat, label)
                    last_captured_label = label
                    print(f"Added sample for '{label}'. Total samples: {len(trainer.X)}")
            else:
                print("No hand detected to capture.")
        elif key == ord('s'):
            trainer.save()
            print(f"Saved dataset to {DATA_PATH}")
        elif key == ord('l'):
            trainer.load()
            print(f"Loaded dataset from {DATA_PATH}, samples: {len(trainer.X)}")
        elif key == ord('d'):
            # Delete last captured sample (or last sample overall)
            if trainer.X:
                removed_feat = trainer.X.pop()
                removed_label = trainer.y.pop()
                print(f"Removed last sample for label '{removed_label}'. Remaining: {len(trainer.X)}")
            else:
                print("No samples to remove.")
        elif key == ord('e'):
            # Export to CSV for offline analysis
            if trainer.X:
                X = np.stack(trainer.X)
                y = np.array(trainer.y, dtype=object)
                np.savez("exported_gestures.npz", X=X, y=y)
                print("Exported dataset to exported_gestures.npz")
            else:
                print("No dataset to export.")
        elif key == ord('T'):
            # Trigger offline training script (train.py)
            print("Starting offline training (train.py). This may take a while...")
            try:
                import subprocess
                subprocess.run(["python", "train.py"], check=True)
                # reload model if created
                if os.path.exists(MODEL_PATH):
                    import joblib
                    sklearn_model = joblib.load(MODEL_PATH)
                    print("Training finished and model loaded.")
            except Exception as e:
                print("Training failed:", e)
    
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()