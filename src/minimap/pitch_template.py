"""Render a top-down 2D pitch and overlay player positions.

Pitch coordinates use corner-origin convention (matches src.projection.homography):
    (0, 0) = bottom-left corner, (105, 68) = top-right corner, units = meters.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

# allow running this file standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.clustering.team_color import TEAM_DRAW_COLORS

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# Minimap render size in pixels
MINIMAP_W = 525  # 5 px per meter
MINIMAP_H = 340

PITCH_COLOR = (50, 130, 50)     # BGR green
LINE_COLOR = (255, 255, 255)
LINE_THICKNESS = 2

# Highlight visuals: bright yellow, bigger radius, fading trail
HIGHLIGHT_COLOR = (0, 255, 255)  # BGR yellow
HIGHLIGHT_RADIUS = 10
TRAIL_THICKNESS = 2


def world_to_pixel(X, Y):
    """Convert pitch coordinates in meters -> minimap pixel coordinates.

    Pitch origin (0,0) is bottom-left; minimap pixel (0,0) is top-left.
    So Y must be flipped.
    """
    px = X / PITCH_LENGTH_M * MINIMAP_W
    py = (PITCH_WIDTH_M - Y) / PITCH_WIDTH_M * MINIMAP_H
    return int(px), int(py)


def draw_pitch():
    """Return a fresh minimap canvas with the pitch lines drawn.

    Returns an HxWx3 uint8 BGR image.
    """
    img = np.full((MINIMAP_H, MINIMAP_W, 3), PITCH_COLOR, dtype=np.uint8)

    # 外框
    pt_bl = world_to_pixel(0, 0)
    pt_tr = world_to_pixel(105, 68)
    cv2.rectangle(img, pt_bl, pt_tr, LINE_COLOR, LINE_THICKNESS)

    # 中線
    pt_mid_bot = world_to_pixel(52.5, 0)
    pt_mid_top = world_to_pixel(52.5, 68)
    cv2.line(img, pt_mid_bot, pt_mid_top, LINE_COLOR, LINE_THICKNESS)

    # 中圈
    center = world_to_pixel(52.5, 34)
    radius = int(9.15 / PITCH_LENGTH_M * MINIMAP_W)
    cv2.circle(img, center, radius, LINE_COLOR, LINE_THICKNESS)

    # 左禁區
    pt_lp_bl = world_to_pixel(0, 13.84)
    pt_lp_tr = world_to_pixel(16.5, 54.16)
    cv2.rectangle(img, pt_lp_bl, pt_lp_tr, LINE_COLOR, LINE_THICKNESS)

    # 右禁區
    pt_rp_bl = world_to_pixel(88.5, 13.84)
    pt_rp_tr = world_to_pixel(105, 54.16)
    cv2.rectangle(img, pt_rp_bl, pt_rp_tr, LINE_COLOR, LINE_THICKNESS)

    # 小禁區 (goal area): 5.5 m deep, extends 5.5 m beyond each goal post.
    # Goal posts at Y = 30.34 and 37.66 -> goal area spans Y = 24.84 to 43.16.
    # Left small box: X = 0 to 5.5
    cv2.rectangle(img, world_to_pixel(0, 24.84), world_to_pixel(5.5, 43.16),
                  LINE_COLOR, LINE_THICKNESS)
    # Right small box: X = 99.5 to 105
    cv2.rectangle(img, world_to_pixel(99.5, 24.84), world_to_pixel(105, 43.16),
                  LINE_COLOR, LINE_THICKNESS)

    # 禁區弧(penalty arcs / "D"): radius 9.15 m centered on penalty spot.
    # Only the part outside the penalty area is visible. Penalty spot is
    # 11 m from goal line; box extends 16.5 m, so the arc-vs-box-edge
    # half-angle = acos((16.5 - 11) / 9.15) ~ 53 degrees.
    PENALTY_RADIUS = 9.15
    arc_half_deg = float(np.degrees(np.arccos((16.5 - 11) / PENALTY_RADIUS)))
    _draw_arc_world(img, 11, 34, PENALTY_RADIUS, -arc_half_deg, arc_half_deg)
    _draw_arc_world(img, 105 - 11, 34, PENALTY_RADIUS,
                    180 - arc_half_deg, 180 + arc_half_deg)

    return img


def _draw_arc_world(img, cx_m, cy_m, radius_m, angle_start_deg, angle_end_deg,
                    num_points=30):
    """Draw an arc by sampling points in world coords (Y-up math convention),
    converting each to pixel, and connecting with polylines."""
    angles = np.linspace(angle_start_deg, angle_end_deg, num_points)
    pts = [world_to_pixel(cx_m + radius_m * np.cos(np.radians(a)),
                          cy_m + radius_m * np.sin(np.radians(a)))
           for a in angles]
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False,
                  LINE_COLOR, LINE_THICKNESS)


def draw_player(img, X, Y, color=(0, 0, 255), radius=5):
    """Draw a single player dot at pitch coords (X, Y) on the minimap.

    img: minimap canvas from draw_pitch()
    X, Y: meters in corner-origin convention
    color: BGR tuple, default red
    radius: circle radius in pixels
    """
    # np.isfinite catches NaN/inf -- pure < / > comparisons miss them
    # because NaN compares False against everything.
    if not (np.isfinite(X) and np.isfinite(Y)):
        return
    if X < 0 or X > PITCH_LENGTH_M or Y < 0 or Y > PITCH_WIDTH_M:
        return

    px, py = world_to_pixel(X, Y)
    cv2.circle(img, (px, py), radius, color, -1)


def draw_trail(img, positions, color=HIGHLIGHT_COLOR):
    """Draw a fading trail through past pitch positions.

    positions: list of (X_m, Y_m), oldest first. Older segments are dimmer.
    """
    if not positions:
        return
    clean = [(x, y) for x, y in positions
             if np.isfinite(x) and np.isfinite(y)]
    if len(clean) < 2:
        return
    pts = [world_to_pixel(x, y) for x, y in clean]
    n = len(pts)
    for i in range(1, n):
        # Linear fade: newest = full brightness, oldest ~= 1/n.
        frac = i / n
        seg_color = tuple(int(ch * frac) for ch in color)
        cv2.line(img, pts[i - 1], pts[i], seg_color, TRAIL_THICKNESS)


def render_frame(detections, highlight_track_ids=None, trail_positions=None):
    """Convenience: draw all detections on a fresh pitch.

    detections: list of dicts with 'pitch_xy' key, e.g. output of
                src.projection.homography.project_bboxes
    highlight_track_ids: iterable of track IDs treated as the same player;
                         their dots are drawn yellow + larger, all others
                         keep team colors.
    trail_positions: list of past (X, Y) for the highlighted player
                     (oldest first). Drawn under the dots.
    """
    canvas = draw_pitch()

    if highlight_track_ids is not None and trail_positions:
        draw_trail(canvas, trail_positions)

    for d in detections:
        if d.get('pitch_xy') is None:
            continue
        X, Y = d['pitch_xy']
        if highlight_track_ids is not None and d.get('track_id') in highlight_track_ids:
            draw_player(canvas, X, Y, color=HIGHLIGHT_COLOR,
                        radius=HIGHLIGHT_RADIUS)
        else:
            color = TEAM_DRAW_COLORS.get(d.get('team_id'), TEAM_DRAW_COLORS[None])
            draw_player(canvas, X, Y, color=color)
    return canvas


if __name__ == "__main__":
    # Smoke test: draw an empty pitch and a few synthetic players
    canvas = draw_pitch()

    fake_detections = [
        {'track_id': 1, 'pitch_xy': (20, 30)},
        {'track_id': 2, 'pitch_xy': (52.5, 34)},  # dead center
        {'track_id': 3, 'pitch_xy': (90, 50)},
    ]
    for d in fake_detections:
        draw_player(canvas, *d['pitch_xy'])

    cv2.imshow("minimap", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
