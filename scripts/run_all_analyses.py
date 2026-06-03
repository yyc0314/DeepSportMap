"""Run all evaluation analyses sequentially and print clear section headers.

After UI fixes are done, this single command produces every analysis
needed for the report's Limitations + Methodology + Results sections.

Estimated runtime: ~50-60 min on RTX-class GPU.

Usage:
    conda activate pnlcalib
    python scripts/run_all_analyses.py
"""
import subprocess
import sys
import time


# (label, command list)
ANALYSES = [
    ("(c) K-means team accuracy vs GT  (3 clips, ~15 min)",
     [sys.executable, "scripts/analyze_team_accuracy.py",
      "SNGS-119", "SNGS-147", "SNGS-148"]),

    ("(b) Ablation baseline: H-fallback ON (max_persist=30, default)  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-148",
      "--max-frames", "0", "--max-persist-frames", "30"]),

    ("(b) Ablation comparison: H-fallback OFF (max_persist=0)  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-148",
      "--max-frames", "0", "--max-persist-frames", "0"]),

    ("(a) Threshold sensitivity: 2 m  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-119",
      "--max-frames", "0", "--threshold", "2"]),
    ("(a) Threshold sensitivity: 3 m  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-119",
      "--max-frames", "0", "--threshold", "3"]),
    ("(a) Threshold sensitivity: 5 m  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-119",
      "--max-frames", "0", "--threshold", "5"]),
    ("(a) Threshold sensitivity: 8 m  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-119",
      "--max-frames", "0", "--threshold", "8"]),
    ("(a) Threshold sensitivity: 10 m  (~5 min)",
     [sys.executable, "scripts/eval_one_clip.py", "SNGS-119",
      "--max-frames", "0", "--threshold", "10"]),
]


def main():
    overall_start = time.time()
    print("=" * 78)
    print(f"  Running {len(ANALYSES)} analyses sequentially")
    print(f"  Estimated total runtime: ~50-60 min")
    print("=" * 78)

    for i, (label, cmd) in enumerate(ANALYSES, start=1):
        print(f"\n\n{'=' * 78}")
        print(f"  [{i}/{len(ANALYSES)}] {label}")
        print(f"{'=' * 78}")
        t0 = time.time()
        result = subprocess.run(cmd)
        dt = (time.time() - t0) / 60
        if result.returncode != 0:
            print(f"  ⚠ FAILED with exit code {result.returncode}")
        else:
            print(f"  ✓ Done in {dt:.1f} min")

    total_min = (time.time() - overall_start) / 60
    print(f"\n\n{'=' * 78}")
    print(f"  ALL ANALYSES DONE in {total_min:.1f} min total")
    print("=" * 78)
    print("\nNext: scroll up through the output, copy these numbers into a notes file:")
    print("  - (c) K-means team accuracy per clip (3 numbers)")
    print("  - (b) median_error_m + mean_match_ratio for BOTH ablation runs (4 numbers)")
    print("  - (a) median_error_m + mean_match_ratio for EACH threshold (10 numbers)")


if __name__ == "__main__":
    main()
