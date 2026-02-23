# Sign Language Detector — Enhanced

Usage overview:

- Run live detector:

```bash
python sign.py
```

- Keys while running:
  - `c` — capture current hand pose (you will be prompted to type a label)
  - `s` — save captured dataset to `gesture_data.npz`
  - `l` — load dataset from `gesture_data.npz`
  - `d` — delete last captured sample
  - `e` — export dataset to `exported_gestures.npz`
  - `T` — run `train.py` to train an offline classifier and save `model.pkl`
  - `q` — quit

- After collecting ~10–30 samples per label: run `T` to train a RandomForest model. The detector will automatically load `model.pkl` if present and use it for predictions.

Dependencies:

```bash
pip install -r requirements.txt
```

Notes:
- Collect samples from varied angles and lighting for better generalization.
- Use `d` to remove bad captures, and `s` to save progress frequently.
