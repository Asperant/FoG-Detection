"""Run the FoG-STAR descriptive analysis and create figures."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fog_detection.eda import analyze_dataset  # noqa: E402


if __name__ == "__main__":
    summary = analyze_dataset(ROOT / "data" / "raw", ROOT / "artifacts" / "results", ROOT / "artifacts" / "figures")
    print(f"Analyzed {summary['schema']['sensor_rows']:,} sensor rows and {summary['participants']['sensor_subject_count']} subjects.")
    print(f"FoG events: {summary['labels']['event_count']:,}; results: artifacts/results/eda_summary.json")
    print("Figures: artifacts/figures/")
