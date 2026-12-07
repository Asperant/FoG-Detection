"""Run a small synthetic end-to-end smoke test (not research results)."""

from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fog_detection.evaluation import binary_metrics, make_splits  # noqa: E402
from fog_detection.features import extract_features  # noqa: E402
from fog_detection.models import fit_cnn, fit_random_forest  # noqa: E402
from fog_detection.preprocessing import CHANNELS, load_windows, process_dataset  # noqa: E402
from fog_detection.selection import DiscretizedMRMR  # noqa: E402


def main() -> None:
    rows = []
    rng = np.random.default_rng(42)
    for subject in range(1, 11):
        t = np.arange(600) / 60
        # Two 5-second classes per subject; class differences are deliberately synthetic.
        fog = np.repeat([0, 1], 300)
        frequency = np.where(fog == 1, 5.0, 1.5)
        signal = np.sin(2 * np.pi * frequency * t) + rng.normal(0, 0.03, len(t))
        for i in range(len(t)):
            row = {"timestamp": t[i], "subjectID": subject, "sessionID": 1, "taskID": 1, "fog": int(fog[i]), "activity": 0, "fog_severity": 0}
            row.update({channel: signal[i] * (1 + c * 0.001) for c, channel in enumerate(CHANNELS)})
            rows.append(row)
    frame = pd.DataFrame(rows)
    with tempfile.TemporaryDirectory(prefix="fog-smoke-") as tmp:
        processed = Path(tmp) / "processed"
        report = process_dataset(frame, processed, input_hash="synthetic-smoke")
        windows, metadata, channels, _ = load_windows(processed)
        assert report["selected_sensor_configuration"] == "all_24"
        assert windows.shape[1:] == (24, 120)
        assert {0, 1} == set(metadata.label.unique())
        features, names = extract_features(windows, channels)
        selector = DiscretizedMRMR(30, 10).fit(features[: len(features) // 2], metadata.label.to_numpy()[: len(features) // 2], names)
        folds = make_splits(metadata, seed=42, outer_folds=5)
        fold = folds[0]
        tr = np.asarray(fold["train_indices"])
        va = np.asarray(fold["validation_indices"])
        te = np.asarray(fold["test_indices"])
        rf, _ = fit_random_forest(features[tr][:, selector.indices_], metadata.label.to_numpy()[tr])
        rf_prob = rf.predict_proba(features[te][:, selector.indices_])[:, 1]
        assert 0 <= binary_metrics(metadata.label.to_numpy()[te], (rf_prob >= 0.5), rf_prob)["accuracy"] <= 1
        model_path = Path(tmp) / "cnn.pt"
        _, details, probs, _, _, _ = fit_cnn(windows, metadata.label.to_numpy(), tr, va, model_path, max_epochs=2, patience=1)
        assert len(probs) == len(va) and details["epochs_run"] <= 2
        assert np.isfinite(probs).all()
    print("Synthetic preprocessing → features → mRMR → patient splits → RF/CNN smoke test passed; no synthetic values were saved as study results.")


if __name__ == "__main__":
    main()
