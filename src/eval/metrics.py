"""Evaluate one frame's predicted players against GSR ground truth.

For each frame:
    1. Build an N x M cost matrix of pitch-coord Euclidean distances
       (N = number of pred players, M = number of GT players).
    2. Hungarian-match them with scipy.optimize.linear_sum_assignment.
       This gives an optimal 1-to-1 assignment minimizing total distance.
    3. Filter out pairs whose distance exceeds match_threshold_m
       (those are not the same player -- counted as misses).
    4. Report median error of accepted matches + counts.

Default match_threshold_m=5.0:
    Soccer-scale gate. A predicted player within 5m of a GT player is
    plausibly the same person; further away is almost certainly someone
    else (or a false detection / missed detection).

Smoke test (synthetic data) in __main__.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_frame(pred, gt, match_threshold_m=5.0):
    """Match predicted players to GT players and compute frame metrics.

    Args:
        pred: list of {'pitch_xy': (X, Y), ...} -- our pipeline output
        gt:   list of {'pitch_xy': (X, Y), ...} -- from load_gsr.load_clip()
        match_threshold_m: pairs with distance > this are not counted matched

    Returns:
        {'median_error_m': float | None,   # None if no matches in this frame
         'matched':        int,            # accepted pairs (<= threshold)
         'pred_total':     int,
         'gt_total':       int}
    """
    # Early exit for empty sides.
    if not pred or not gt:
        return {"median_error_m": None,
                "matched":     0,
                "pred_total":  len(pred),
                "gt_total":    len(gt),
                "distances":   []}

    # Stack the (X, Y) tuples into numpy arrays for vectorized distance.
    p = np.array([d["pitch_xy"] for d in pred])   # shape (N, 2)
    g = np.array([d["pitch_xy"] for d in gt])     # shape (M, 2)

    # TODO 1: build the N x M distance matrix.
    # cost[i, j] = euclidean distance between pred[i] and gt[j] (in meters).
    # Hint: broadcasting + np.linalg.norm.
    diff = p[:, None, :] - g[None, :, :]    # shape (N, M, 2)
    cost = np.linalg.norm(diff, axis=2)     # shape (N, M)
    
    # TODO 2: run Hungarian assignment.
    # linear_sum_assignment returns two arrays of indices:
    #   row_ind[k] = which pred (row) is matched in the k-th pair
    #   col_ind[k] = which gt   (col) is matched in the k-th pair
    # If N != M it matches only min(N, M) pairs (the smaller side).
    row_ind, col_ind = linear_sum_assignment(cost)

    # TODO 3: collect distances for matches within threshold.
    # For each (i, j) in zip(row_ind, col_ind):
    #   if cost[i, j] <= match_threshold_m:
    #       remember cost[i, j] in a list
    matched_distances = []
    for i,j in zip(row_ind, col_ind):
        if cost[i, j] <= match_threshold_m:
            matched_distances.append(cost[i, j])

    return {
        "median_error_m": float(np.median(matched_distances)) if matched_distances else None,
        "matched":     len(matched_distances),
        "pred_total":  len(pred),
        "gt_total":    len(gt),
        "distances":   [float(d) for d in matched_distances],  # individual pair distances
    }


def main():
    # Synthetic smoke test: GT at fixed positions, pred = GT + small noise.
    gt = [
        {"pitch_xy": (10.0, 20.0)},
        {"pitch_xy": (50.0, 30.0)},
        {"pitch_xy": (90.0, 40.0)},
    ]
    pred = [
        {"pitch_xy": (11.0, 21.0)},   # ~1.4 m from gt[0]
        {"pitch_xy": (50.5, 30.5)},   # ~0.7 m from gt[1]
        {"pitch_xy": (95.0, 45.0)},   # ~7.1 m from gt[2] -- beyond threshold
        {"pitch_xy": (5.0,  5.0)},    # extra pred, far from everything
    ]
    out = evaluate_frame(pred, gt, match_threshold_m=5.0)
    print("Smoke test result:")
    for k, v in out.items():
        print(f"  {k:>16} = {v}")
    print("\nExpected roughly:")
    print("    median_error_m ~= 1.0   (median of [1.4, 0.7])")
    print("    matched         = 2     (third pair was > 5m, dropped)")
    print("    pred_total      = 4")
    print("    gt_total        = 3")


if __name__ == "__main__":
    main()
