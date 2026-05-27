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

    return img


def draw_player(img, X, Y, color=(0, 0, 255), radius=5):
    """Draw a single player dot at pitch coords (X, Y) on the minimap.

    img: minimap canvas from draw_pitch()
    X, Y: meters in corner-origin convention
    color: BGR tuple, default red
    radius: circle radius in pixels
    """
    if X < 0 or X > PITCH_LENGTH_M or Y < 0 or Y > PITCH_WIDTH_M:
        return

    px, py = world_to_pixel(X, Y)
    cv2.circle(img, (px, py), radius, color, -1)


def render_frame(detections):
    """Convenience: draw all detections on a fresh pitch.

    detections: list of dicts with 'pitch_xy' key, e.g. output of
                src.projection.homography.project_bboxes
    """
    canvas = draw_pitch()
    for d in detections:
        if d.get('pitch_xy') is None:
            continue
        X, Y = d['pitch_xy']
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
