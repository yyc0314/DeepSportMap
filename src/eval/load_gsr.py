"""Load SoccerNet-GSR ground truth annotations for one clip.

GSR JSON schema (relevant fields):
    annotations[i]:
        image_id        str like "3147000001". Last 6 chars = 1-based frame idx.
        track_id        int (GT identity, separate from our pipeline tracker)
        supercategory   "object" (players/ball) or "pitch" (line annotations)
        attributes:
            role        "player" | "goalkeeper" | "ball" | "referee"
            team        "left" | "right" | None
            jersey      str like "20" | None
        bbox_pitch:
            x_bottom_middle, y_bottom_middle    centered origin, meters
                                                X in [-52.5, +52.5]
                                                Y in [-34, +34]

Conversion to our pipeline's corner-origin (0,0 = bottom-left, 105 x 68 m):
    X_corner = x_bottom_middle + 52.5
    Y_corner = y_bottom_middle + 34

(Y axis direction is unverified -- if metrics.py later shows a systematic
Y mismatch between pred and GT, flip with: Y_corner = 34 - y_bottom_middle)

Usage:
    python src/eval/load_gsr.py "C:/Dev/SoccerNet/gamestate-2024/SNGS-147/Labels-GameState.json"
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

# Roles we keep. Ball and referee excluded -- our M2 doesn't predict them.
KEEP_ROLES = {"player", "goalkeeper"}


def load_clip(json_path, keep_roles=None):
    """Parse one Labels-GameState.json.

    Args:
        json_path: path to Labels-GameState.json
        keep_roles: set of role strings to keep. Defaults to
                    {'player', 'goalkeeper'}.
                    Pass {'player', 'goalkeeper', 'referee'} when referee
                    labels are needed (e.g. UI labeling); the caller is
                    responsible for excluding refs from metric computation.

    Returns:
        dict[int, list[dict]] keyed by 1-based frame index.
        Each list entry:
            {'track_id': int, 'pitch_xy': (X, Y), 'team': str|None,
             'role': str, 'jersey': str|None}
    """
    if keep_roles is None:
        keep_roles = KEEP_ROLES

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = defaultdict(list)

    for ann in data["annotations"]:

        if ann.get("supercategory") != "object" or ann["attributes"]["role"] not in keep_roles:
            continue

        # TODO 2: parse frame index from image_id.
        # image_id looks like "3147000001". The last 6 chars are the
        # 1-based frame number ("000001" -> 1).
        # Hint: int(some_string[-6:])
        frame_idx = int(ann["image_id"][-6:])

        # TODO 3: convert pitch coords from centered to corner origin.
        # Use the formulas in the module docstring at the top.
        bp = ann["bbox_pitch"]
        if bp is None:
              continue
        x = bp["x_bottom_middle"] + PITCH_LENGTH / 2
        y = PITCH_WIDTH / 2 - bp["y_bottom_middle"]

        # TODO 4: append the player dict to frames[frame_idx].
        # Required keys: track_id, pitch_xy, team, role, jersey
        # Read team/role/jersey from ann["attributes"][...].
        frames[frame_idx].append({
            "track_id": ann["track_id"],
            "pitch_xy": (x, y),
            "team": ann["attributes"]["team"],
            "role": ann["attributes"]["role"],
            "jersey": ann["attributes"]["jersey"],
        })

    return dict(frames)


def main():
    if len(sys.argv) != 2:
        print("Usage: python src/eval/load_gsr.py <Labels-GameState.json>")
        sys.exit(1)

    frames = load_clip(Path(sys.argv[1]))
    print(f"Loaded {len(frames)} frames")

    # Print the first labeled frame for quick inspection.
    first = min(frames.keys())
    print(f"\nFrame {first} -- {len(frames[first])} players:")
    for p in frames[first]:
        x, y = p["pitch_xy"]
        print(f"  track={p['track_id']:>3}  team={str(p['team']):>5}  "
              f"role={p['role']:>10}  jersey={str(p['jersey']):>4}  "
              f"pitch=({x:5.1f}, {y:5.1f})")


if __name__ == "__main__":
    main()
