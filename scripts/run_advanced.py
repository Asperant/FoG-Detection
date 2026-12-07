"""Run isolated advanced experiments without modifying baseline artifacts."""

from __future__ import annotations

import argparse

from fog_detection.advanced import (
    initialize_advanced,
    run_d4_threshold_optimization,
    run_d5_rf_optimization,
    run_d6_feature_count,
    run_d7_cnn_optimization,
    run_d8_multiscale,
    run_d9_focal_loss,
    run_d10_xgboost,
    run_d11_ensemble,
    run_d12_sensor_ablation,
    run_d13_temporal,
    run_d14_event_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("p0", "p1", "p2", "all", "D4", "D5", "D6", "D7", "D8", "D9", "D10", "D11", "D12", "D13", "D14"), default="p0")
    args = parser.parse_args()
    config = initialize_advanced()
    runners = {
        "D4": run_d4_threshold_optimization,
        "D5": run_d5_rf_optimization,
        "D6": run_d6_feature_count,
        "D7": run_d7_cnn_optimization,
        "D8": run_d8_multiscale,
        "D9": run_d9_focal_loss,
        "D10": run_d10_xgboost,
        "D11": run_d11_ensemble,
        "D12": run_d12_sensor_ablation,
        "D13": run_d13_temporal,
        "D14": run_d14_event_evaluation,
    }
    stages = {
        "p0": ("D4", "D5", "D6", "D12"),
        "p1": ("D7", "D8", "D9", "D10"),
        "p2": ("D11", "D13", "D14"),
        "all": ("D4", "D5", "D6", "D12", "D7", "D8", "D9", "D10", "D11", "D13", "D14"),
    }
    if args.stage in stages:
        for stage in stages[args.stage]:
            runners[stage](config)
    else:
        runners[args.stage](config)


if __name__ == "__main__":
    main()
