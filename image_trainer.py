import os
import cv2
import mediapipe as mp
import numpy as np
from sign import extract_features, KNNTrainer

# MediaPipe setup for static image processing
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# Trainer setup — load existing data to append to it
trainer = KNNTrainer()
trainer.load()
existing_count = len(trainer.X)

DATASET_DIR = "dataset"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not os.path.isdir(DATASET_DIR):
    print(f"[ERROR] Dataset folder '{DATASET_DIR}' not found in the current directory.")
    exit(1)

added = 0
skipped = 0

labels = sorted(
    entry.name for entry in os.scandir(DATASET_DIR) if entry.is_dir()
)

if not labels:
    print(f"[ERROR] No sub-folders found inside '{DATASET_DIR}'. "
          "Create one folder per label (e.g., dataset/THUMBS_UP/).")
    exit(1)

print(f"Found {len(labels)} label(s): {', '.join(labels)}")
print(f"Existing samples in dataset: {existing_count}\n")

for label in labels:
    label_dir = os.path.join(DATASET_DIR, label)
    image_files = [
        f for f in os.listdir(label_dir)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    ]

    label_added = 0
    label_skipped = 0

    for filename in image_files:
        image_path = os.path.join(label_dir, filename)
        image_bgr = cv2.imread(image_path)

        if image_bgr is None:
            print(f"  [WARN] Could not read image: {image_path}")
            label_skipped += 1
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if not results.multi_hand_landmarks:
            label_skipped += 1
            continue

        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
            feat = extract_features(landmarks)
            trainer.add_sample(feat, label)
            label_added += 1

    print(f"  [{label}] added: {label_added}, skipped (no hand detected): {label_skipped}")
    added += label_added
    skipped += label_skipped

# Save merged dataset
if added > 0:
    trainer.save()
    print(f"\nDone. Added {added} new sample(s) to gesture_data.npz "
          f"(total samples now: {existing_count + added}).")
else:
    print("\nNo new samples were added. gesture_data.npz was not modified.")

if skipped > 0:
    print(f"{skipped} image(s) were skipped because no hand was detected.")

hands.close()
