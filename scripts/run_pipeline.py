"""Run the cached FoG-STAR preprocessing and five-fold experiments."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fog_detection.experiment import run_experiments  # noqa: E402


if __name__ == "__main__":
    summary = run_experiments()
    print(f"Completed status={summary['status']} windows={summary['window_count']:,} channels={len(summary['selected_channels'])} features={summary['feature_count']}")
    for name, result in summary["model_summaries"].items():
        pooled = result["pooled_oof"]
        print(f"{name}: F1={pooled['f1']:.3f}, ROC-AUC={pooled['roc_auc']:.3f}, AP={pooled['average_precision']:.3f}")
