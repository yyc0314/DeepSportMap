"""Correlate evaluation results with GSR action_class.

For each clip in the eval CSV, read its `info.action_class` from
GSR Labels-GameState.json, group results by class, and report
aggregate metrics per class.

Hypothesis being tested:
    Calibration failure (drives matched_ratio drop) correlates with
    camera mode -- close-up + replay shots triggered by certain
    action classes (Goal celebrations, Free-kicks, Penalties) cause
    more failures than continuous play actions (Throw-in, Clearance).

Usage:
    python scripts/analyze_action_class.py eval_results_20260531_015422.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


GSR_ROOT = Path("C:/Dev/SoccerNet/gamestate-2024")


def get_action_class(clip_name):
    """Read `info.action_class` from a clip's Labels-GameState.json."""
    json_path = GSR_ROOT / clip_name / "Labels-GameState.json"
    if not json_path.exists():
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("info", {}).get("action_class")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Path to eval_results_*.csv")
    parser.add_argument("--output", "-o", default=None,
                        help="Optional path to write the aggregate CSV.")
    args = parser.parse_args()

    by_action = defaultdict(list)
    skipped = 0
    with open(args.csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["status"] != "ok":
                skipped += 1
                continue
            action = get_action_class(row["clip"])
            if action is None:
                skipped += 1
                continue
            by_action[action].append({
                "clip":             row["clip"],
                "median_error_m":   float(row["median_error_m"]),
                "mean_match_ratio": float(row["mean_match_ratio"]),
                "no_pred":          int(row["no_pred"]),
                "frames":           int(row["frames"]),
            })

    print(f"Skipped {skipped} rows (status != ok or missing JSON)\n")

    rows = []
    for action, clips in by_action.items():
        rows.append({
            "action_class":  action,
            "n_clips":       len(clips),
            "median_err_m":  float(np.mean([c["median_error_m"] for c in clips])),
            "match_ratio":   float(np.mean([c["mean_match_ratio"] for c in clips])),
            "no_pred_pct":   float(np.mean([c["no_pred"] / c["frames"] for c in clips])),
        })
    # Sort by match_ratio descending (best calibration first).
    rows.sort(key=lambda r: -r["match_ratio"])

    print(f"{'action_class':<22} {'N':>4} {'med_err_m':>10} {'match_ratio':>12} {'no_pred_pct':>12}")
    print("-" * 64)
    for r in rows:
        print(f"{r['action_class']:<22} {r['n_clips']:>4} {r['median_err_m']:>10.3f} "
              f"{r['match_ratio']:>12.1%} {r['no_pred_pct']:>12.1%}")

    if len(rows) >= 2:
        best, worst = rows[0], rows[-1]
        print(f"\nBest calibration robustness:  {best['action_class']} "
              f"({best['match_ratio']:.1%} matched, {best['no_pred_pct']:.1%} no_pred)")
        print(f"Worst calibration robustness: {worst['action_class']} "
              f"({worst['match_ratio']:.1%} matched, {worst['no_pred_pct']:.1%} no_pred)")
        gap = best['match_ratio'] - worst['match_ratio']
        print(f"Spread: {gap:.1%} matched_ratio gap between best and worst action class.")

    if args.output:
        out_path = Path(args.output)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote aggregate CSV: {out_path}")


if __name__ == "__main__":
    main()
