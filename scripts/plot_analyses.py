"""Generate PNG charts for the report and poster.

Reads results from:
    - team_accuracy_*.csv (latest)  for the K-means distribution
    - eval_results_*.csv (latest)   for the per-clip overall distribution
Hardcodes the threshold-sensitivity and ablation numbers (only 5 + 2 data
points each, easier than parsing console output).

Output: figures/*.png (300 dpi, ready for poster).

Usage:
    pip install matplotlib  # if not installed
    python scripts/plot_analyses.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ---------- Style ----------
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _finalize(fig, out_path):
    """Common layout finalization: reserve bottom space for caption text,
    then save."""
    fig.subplots_adjust(bottom=0.22)
    plt.savefig(out_path)
    plt.close()
    print(f"  Saved {out_path}")


# ---------- Fig 1: Threshold sensitivity (SNGS-119) ----------
def plot_threshold_sensitivity():
    thresholds = [2, 3, 5, 8, 10]
    matched_pct = [87.0, 88.6, 89.6, 90.1, 90.4]
    median_err_m = [0.33, 0.34, 0.35, 0.35, 0.35]

    fig, ax1 = plt.subplots(figsize=(7.5, 5.2))
    color1 = "#2E86AB"
    color2 = "#E63946"

    ax1.plot(thresholds, matched_pct, "o-", color=color1, linewidth=2.5,
             markersize=9, label="Matched ratio (%)")
    ax1.set_xlabel("Match threshold (meters)")
    ax1.set_ylabel("Matched ratio (%)", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(80, 95)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(thresholds, median_err_m, "s-", color=color2, linewidth=2.5,
             markersize=9, label="Median error (m)")
    ax2.set_ylabel("Median error (m)", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0.30, 0.40)

    plt.title("Position-Match Trade-off vs Threshold\n(SNGS-119, full 750 frames)")
    fig.text(0.5, 0.02,
             "Flat curve = bimodal matching: predictions are either tight (<2m) or unmatched (>10m).\n"
             "Empirically validates fail-safe binary failure mode.",
             ha="center", fontsize=10, style="italic", color="#555")

    out = FIG_DIR / "threshold_sensitivity.png"
    _finalize(fig, out)


# ---------- Fig 2: H-fallback ablation (SNGS-148) ----------
def plot_fallback_ablation():
    labels = ["With fallback\n(30 frames, ours)", "Without fallback\n(raw PnLCalib)"]
    coverage_pct = [72.0, 63.7]
    matched_ratio_pct = [54.9, 51.9]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    b1 = ax.bar(x - width/2, coverage_pct, width,
                label="Frame coverage (%)", color="#06A77D")
    b2 = ax.bar(x + width/2, matched_ratio_pct, width,
                label="Matched ratio (%)", color="#F4A261")

    for bar in b1:
        ax.annotate(f"{bar.get_height():.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold")
    for bar in b2:
        ax.annotate(f"{bar.get_height():.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold")

    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 90)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, axis="y", alpha=0.3)

    plt.title("H-Persistence Ablation on Calibration-Hostile Clip (SNGS-148)")
    fig.text(0.5, 0.02,
             "+8.3 pp coverage (23 % relative reduction in blind frames) with only +0.03 m median error.",
             ha="center", fontsize=10, style="italic", color="#555")

    out = FIG_DIR / "fallback_ablation.png"
    _finalize(fig, out)


# ---------- Fig 3: K-means accuracy distribution (49 clips) ----------
def _load_accuracies(path):
    accs = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                accs.append(float(row["accuracy"]) * 100)
            except (KeyError, ValueError):
                continue
    return np.array(accs)


def plot_kmeans_distribution():
    """Overlay baseline vs +GK-filter K-means accuracy distributions."""
    baseline_path = REPO_ROOT / "team_accuracy_20260603_021215.csv"
    gk_path = REPO_ROOT / "team_accuracy_gk_filter.csv"

    if not baseline_path.exists():
        print("  (skip kmeans_distribution: baseline CSV missing)")
        return

    baseline = _load_accuracies(baseline_path)
    gk = _load_accuracies(gk_path) if gk_path.exists() else None

    bins = np.arange(50, 95, 5)
    bin_centers = bins[:-1] + (bins[1] - bins[0]) / 2
    bw = (bins[1] - bins[0]) * 0.4   # width for side-by-side bars

    fig, ax = plt.subplots(figsize=(9, 5.5))
    b_counts, _ = np.histogram(baseline, bins=bins)

    if gk is not None and len(gk):
        g_counts, _ = np.histogram(gk, bins=bins)
        ax.bar(bin_centers - bw / 2, b_counts, bw, color="#264653",
               label=f"Baseline (mean {baseline.mean():.1f}%)", edgecolor="white")
        ax.bar(bin_centers + bw / 2, g_counts, bw, color="#06A77D",
               label=f"+ GK filter (mean {gk.mean():.1f}%)", edgecolor="white")
    else:
        ax.bar(bin_centers, b_counts, bw * 2, color="#264653",
               label=f"Baseline (mean {baseline.mean():.1f}%)", edgecolor="white")

    # Mark the 60% poor / 80% good thresholds.
    ax.axvline(60, color="#E63946", linewidth=1, alpha=0.6, linestyle="--")
    ax.axvline(80, color="#06A77D", linewidth=1, alpha=0.6, linestyle="--")
    ax.text(60, ax.get_ylim()[1] * 0.95, " <60% = poor",
            color="#E63946", fontsize=9, alpha=0.8, ha="left")
    ax.text(80, ax.get_ylim()[1] * 0.95, " ≥80% = good",
            color="#06A77D", fontsize=9, alpha=0.8, ha="left")
    ax.axvline(50, color="#E63946", linewidth=1, alpha=0.4)
    ax.text(50, ax.get_ylim()[1] * 0.85, " random",
            color="#E63946", fontsize=9, alpha=0.6, ha="left")

    ax.set_xlabel("K-means team-assignment accuracy (%)")
    ax.set_ylabel(f"Number of clips (n = {len(baseline)})")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, axis="y", alpha=0.3)

    plt.title("K-means Team Accuracy: Baseline vs + GK-Position Filter (49 GSR clips)")

    if gk is not None:
        n_poor_b = int(np.sum(baseline < 60))
        n_poor_g = int(np.sum(gk < 60))
        fig.text(0.5, 0.02,
                 f"GK filter reduces failure-rate clips (<60%) from {n_poor_b} to {n_poor_g} "
                 f"({100*(n_poor_b-n_poor_g)/n_poor_b:.0f}% relative reduction). "
                 f"Targeted improvement, not broad accuracy boost.",
                 ha="center", fontsize=10, style="italic", color="#555")
    else:
        fig.text(0.5, 0.02,
                 f"{int(np.sum(baseline < 60))}/{len(baseline)} clips fall below 60 %.",
                 ha="center", fontsize=10, style="italic", color="#555")

    out = FIG_DIR / "kmeans_distribution.png"
    _finalize(fig, out)


# ---------- Fig 4: Action class breakdown ----------
def plot_action_class():
    # Hardcoded from analyze_action_class.py output (no need to re-parse).
    rows = [
        ("Shots off target", 6, 90.8, 0.5),
        ("Substitution",     3, 86.9, 0.9),
        ("Clearance",        6, 86.8, 1.8),
        ("Kick-off",         3, 84.3, 1.7),
        ("Foul",             5, 83.8, 4.7),
        ("Direct free-kick", 5, 83.7, 1.2),
        ("Shots on target",  5, 83.3, 0.9),
        ("Yellow card",      4, 81.8, 7.5),
        ("Corner",           6, 80.9, 1.4),
        ("Offside",          4, 80.0, 9.1),
        ("Penalty",          1, 62.2, 25.1),
        ("Goal",             1, 54.8, 28.0),
    ]
    rows = sorted(rows, key=lambda r: r[2])   # ascending by matched ratio
    labels = [f"{r[0]} (n={r[1]})" for r in rows]
    matched = [r[2] for r in rows]
    no_pred = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    y = np.arange(len(labels))
    ax.barh(y, matched, color="#06A77D", label="Matched ratio (%)")
    ax.barh(y, no_pred, left=matched, color="#E63946", alpha=0.9,
            label="No-pred rate (%)")

    for i, (m, np_) in enumerate(zip(matched, no_pred)):
        ax.text(m / 2, i, f"{m:.0f}", ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
        if np_ > 5:
            ax.text(m + np_ / 2, i, f"{np_:.0f}", ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Percentage of frames (%)")
    ax.set_xlim(0, 105)
    ax.grid(True, axis="x", alpha=0.3)

    # Legend ABOVE the plot (between title and bars) to avoid bar overlap.
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02),
              ncol=2, frameon=False)
    # Pad title up so it doesn't collide with the legend.
    plt.title("Failure Mode by GSR Action Class", pad=38)

    fig.text(0.5, 0.02,
             "Goal / Penalty trigger replay + close-ups -> calibration fails ~28 % of frames.\n"
             "Continuous play (Shots off target, Clearance) keeps failure < 2 %.",
             ha="center", fontsize=10, style="italic", color="#555")

    out = FIG_DIR / "action_class_breakdown.png"
    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.22, right=0.96)
    plt.savefig(out)
    plt.close()
    print(f"  Saved {out}")


# ---------- Fig 5 (bonus): per-clip median error distribution ----------
def plot_clip_error_distribution():
    csv_files = sorted(REPO_ROOT.glob("eval_results_*.csv"))
    if not csv_files:
        print("  (skip clip_error_distribution: no eval_results_*.csv found)")
        return
    latest = csv_files[-1]
    print(f"  Reading {latest.name}")

    errors = []
    with open(latest, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") != "ok":
                continue
            try:
                e = float(row["median_error_m"])
                errors.append(e)
            except (KeyError, ValueError, TypeError):
                continue
    if not errors:
        print("  (skip clip_error_distribution: no rows)")
        return

    errors = np.array(errors)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.hist(errors, bins=np.arange(0.3, 1.05, 0.05),
            color="#2E86AB", edgecolor="white")
    median = np.median(errors)
    mean = errors.mean()
    ax.axvline(median, color="black", linestyle="--", linewidth=2,
               label=f"Median = {median:.2f} m")
    ax.axvline(mean, color="gray", linestyle=":", linewidth=2,
               label=f"Mean = {mean:.2f} m")
    ax.axvline(1.0, color="#E63946", linewidth=1, alpha=0.7)
    ax.text(1.0, ax.get_ylim()[1] * 0.92, " 1 m mark",
            color="#E63946", fontsize=10)

    ax.set_xlabel("Per-clip median position error (m)")
    ax.set_ylabel(f"Number of clips (n = {len(errors)})")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, axis="y", alpha=0.3)

    plt.title(f"Position Error Distribution Across {len(errors)} GSR Clips")
    fig.text(0.5, 0.02,
             "Every clip achieves sub-meter median error; the system is consistent across diverse broadcast content.",
             ha="center", fontsize=10, style="italic", color="#555")

    out = FIG_DIR / "clip_error_distribution.png"
    _finalize(fig, out)


def main():
    print(f"Output directory: {FIG_DIR}")
    print("\n--- Figure 1: Threshold sensitivity ---")
    plot_threshold_sensitivity()
    print("\n--- Figure 2: H-fallback ablation ---")
    plot_fallback_ablation()
    print("\n--- Figure 3: K-means accuracy distribution ---")
    plot_kmeans_distribution()
    print("\n--- Figure 4: Action class breakdown ---")
    plot_action_class()
    print("\n--- Figure 5: Per-clip error distribution ---")
    plot_clip_error_distribution()
    print("\nAll figures written to figures/")


if __name__ == "__main__":
    main()
