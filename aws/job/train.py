import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


def main() -> None:
    data = pd.read_csv(Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")) / "train.csv.gz")
    X, y = data.drop(columns=["label"]), data["label"].to_numpy()
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=0)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X_tr, y_tr)
    accuracy = float(np.mean(model.predict(X_val) == y_val))
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "metrics.json").write_text(json.dumps({"validation_accuracy": accuracy, "rows": int(len(data))}))
    print(f"validation_accuracy={accuracy:.4f} rows={len(data)}", flush=True)


if __name__ == "__main__":
    main()
