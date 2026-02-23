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

# Expanded sign language dictionary (30+ signs)
SIGN_LANGUAGE_DICT = {
    "HELLO": "👋 Hello",
    "GOODBYE": "👋 Goodbye",
    "THANK_YOU": "🙏 Thank You",
    "YES": "✓ Yes",
    "NO": "✗ No",
    "GOOD": "👍 Good",
    "BAD": "👎 Bad",
    "LOVE": "❤️ Love",
    "HELP": "🆘 Help",
    "PLEASE": "🤲 Please",
    "SORRY": "😔 Sorry",
    "OKAY": "👌 Okay",
    "STOP": "🛑 Stop",
    "GO": "➡️ Go",
    "POINT_UP": "☝️ Point Up",
    "POINT_DOWN": "👇 Point Down",
    "PEACE": "✌️ Peace",
    "VICTORY": "🏆 Victory",
    "FIST": "✊ Fist",
    "OPEN_HAND": "✋ Open Hand",
    "THUMBS_UP": "👍 Thumbs Up",
    "THUMBS_DOWN": "👎 Thumbs Down",
    "ROCK": "🤘 Rock On",
    "CALL_ME": "☎️ Call Me",
    "MONEY": "💰 Money",
    "COME": "👈 Come",
    "YOU": "☞ You",
    "WATER": "💧 Water",
    "FOOD": "🍽️ Food",
    "SLEEP": "😴 Sleep",
    "HAPPY": "😊 Happy",
    "SAD": "😢 Sad"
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
    lm = np.array(landmarks)
    d_index_thumb = np.linalg.norm(lm[8] - lm[4])
    d_index_middle = np.linalg.norm(lm[8] - lm[12])
    d_pinky_thumb = np.linalg.norm(lm[20] - lm[4])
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

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def calculate_angle(p1, p2, p3):
    """Calculate angle between three points using vectors"""
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

def is_finger_extended(landmarks, finger_tip_idx, finger_pip_idx):
    """Check if a finger is extended"""
    return calculate_distance(landmarks[finger_tip_idx], landmarks[finger_pip_idx]) > 0.05

def count_extended_fingers(landmarks):
    """Count how many fingers are extended (0-5)"""
    extended = 0
    # Thumb
    if calculate_distance(landmarks[4], landmarks[3]) > 0.04:
        extended += 1
    # Index, Middle, Ring, Pinky
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if landmarks[tip][1] < landmarks[pip][1]:  # Tip above PIP joint
            extended += 1
    return extended

def get_hand_shape(landmarks):
    """Analyze hand shape and return characteristics"""
    wrist = landmarks[0]
    thumb = landmarks[4]
    index = landmarks[8]
    middle = landmarks[12]
    ring = landmarks[16]
    pinky = landmarks[20]
    
    palm_center = np.array([
        (landmarks[5][0] + landmarks[9][0] + landmarks[13][0] + landmarks[17][0]) / 4,
        (landmarks[5][1] + landmarks[9][1] + landmarks[13][1] + landmarks[17][1]) / 4
    ])
    
    extended_count = count_extended_fingers(landmarks)
    
    # Calculate key distances
    thumb_index_dist = calculate_distance(thumb, index)
    index_middle_dist = calculate_distance(index, middle)
    thumb_palm_dist = calculate_distance(thumb, palm_center)
    
    return {
        'extended_fingers': extended_count,
        'thumb_index_dist': thumb_index_dist,
        'index_middle_dist': index_middle_dist,
        'thumb_palm_dist': thumb_palm_dist,
        'index': index,
        'middle': middle,
        'thumb': thumb,
        'palm_center': palm_center
    }

def detect_sign(landmarks):
    """Detect hand sign based on advanced landmark analysis"""
    if not landmarks or len(landmarks) < 21:
        return None
    
    shape = get_hand_shape(landmarks)
    extended = shape['extended_fingers']
    thumb_index = shape['thumb_index_dist']
    index_middle = shape['index_middle_dist']
    thumb_palm = shape['thumb_palm_dist']
    
    wrist = landmarks[0]
    thumb = landmarks[4]
    index = landmarks[8]
    middle = landmarks[12]
    ring = landmarks[16]
    pinky = landmarks[20]
    
    # All fingers extended and spread - OPEN HAND
    if extended == 5 and index_middle > 0.08:
        return "OPEN_HAND"
    
    # Only index and middle extended, spread apart - PEACE/VICTORY
    if extended == 2 and index[0] < middle[0] - 0.05:
        return "PEACE"
    
    # Thumb and index close - OKAY
    if thumb_index < 0.04 and extended <= 1:
        return "OKAY"
    
    # Only thumb extended, pointing up - POINT_UP
    if extended == 1 and thumb[1] < index[1]:
        return "POINT_UP"
    
    # Only index extended pointing - YOU/POINT
    if extended == 1 and index[1] < middle[1]:
        return "YOU"
    
    # Fist - no fingers extended
    if extended == 0:
        return "FIST"
    
    # Thumbs up - thumb pointing up, other closed
    if calculate_distance(thumb, landmarks[2]) < 0.1 and extended == 1 and thumb[1] < wrist[1]:
        return "THUMBS_UP"
    
    # Thumbs down
    if calculate_distance(thumb, landmarks[2]) < 0.1 and extended == 1 and thumb[1] > wrist[1]:
        return "THUMBS_DOWN"
    
    # Rock on - index and pinky extended
    if is_finger_extended(landmarks, 8, 6) and is_finger_extended(landmarks, 20, 18):
        if not is_finger_extended(landmarks, 12, 10):
            return "ROCK"
    
    # Call me - thumb and pinky extended
    if is_finger_extended(landmarks, 4, 3) and is_finger_extended(landmarks, 20, 18):
        return "CALL_ME"
    
    # Hello - open hand with motion indication
    if extended >= 4:
        return "HELLO"
    
    # Love - thumb and index making heart
    if thumb_index < 0.08:
        return "LOVE"
    
    # Point down - index pointing down
    if is_finger_extended(landmarks, 8, 6) and index[1] > landmarks[6][1]:
        return "POINT_DOWN"
    
    return "UNKNOWN"

def main():
    global sklearn_model
    cap = cv2.VideoCapture(0)
    detected_signs = deque(maxlen=10)  # Increased buffer for better averaging
    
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

                # Heuristic detection fallback
                heuristic_label = detect_sign(landmarks)

                # Choose label based on ML confidence, else heuristic
                if ml_label and ml_conf >= 0.65:
                    chosen_label = ml_label
                    chosen_conf = ml_conf
                else:
                    chosen_label = heuristic_label
                    chosen_conf = 0.0

                detected_signs.append(chosen_label)

                # Voting over recent frames
                if detected_signs:
                    sign_counts = {}
                    for s in detected_signs:
                        sign_counts[s] = sign_counts.get(s, 0) + 1
                    most_common = max(sign_counts, key=sign_counts.get)
                    vote_conf = sign_counts[most_common] / len(detected_signs)

                    if most_common and most_common != "UNKNOWN" and (vote_conf > 0.6 or chosen_conf > 0.6):
                        translation = SIGN_LANGUAGE_DICT.get(most_common, most_common)
                        confidence_text = f"Conf: {max(vote_conf, chosen_conf)*100:.0f}%"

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
                print("Captured sample. Enter label (uppercase recommended):")
                label = input().strip()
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