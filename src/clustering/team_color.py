"""Cluster player jersey colors into two teams via K-means.

Strategy:
    Frames 1..warmup_frames : collect a representative jersey color per
                              detected player; team_id stays None.
    After warmup            : fit K-means once on accumulated colors.
    Subsequent frames       : assign each detection's color to the nearest
                              cluster -> team_id (0 or 1).
"""
import numpy as np
import cv2
from sklearn.cluster import KMeans


# BGR colors used to draw each team on the minimap.
TEAM_DRAW_COLORS = {
    0: (0, 0, 255),     # team 0 = red
    1: (255, 80, 0),    # team 1 = blue
    None: (180, 180, 180),  # unknown / warmup phase = gray
}


def extract_jersey_color(frame_bgr, bbox):
    """Extract a single representative color from a player's jersey area.

    frame_bgr: HxWx3 uint8 BGR image (the broadcast frame)
    bbox:      [x1, y1, x2, y2] in image pixels

    Returns: numpy array shape (2,) with [H, S] (HSV without V), or None
             if the bbox is degenerate (zero area, off-frame, etc.).

    Design notes for the implementer:
        - Convert the cropped bbox to HSV (cv2.cvtColor with COLOR_BGR2HSV).
        - We use H and S only, NOT V (value/brightness). V varies a lot
          with lighting/shadow; H+S is much more lighting-invariant.
        - Sample the UPPER HALF of the bbox only — that's the jersey,
          not shorts or grass. Roughly y1 to y1 + (y2-y1) * 0.5.
        - You can also trim the horizontal middle (e.g. middle 60%) to
          avoid arms/background. Optional.
        - Use np.median over the patch (not mean) for robustness to
          outlier pixels (e.g. logos, sponsor patches, white skin).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # TODO #1a: clamp bbox to frame bounds and check it's not degenerate.
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    # TODO #1b: crop the upper half (jersey region).
    jersey_top = y1
    jersey_bot = y1 + int((y2 - y1) * 0.5)
    patch_bgr = frame_bgr[jersey_top:jersey_bot, x1:x2]

    # TODO #1c: convert to HSV, take median of H and S channels.
    patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h_median = np.median(patch_hsv[:, :, 0])
    s_median = np.median(patch_hsv[:, :, 1])
    return np.array([h_median, s_median], dtype=np.float32)


class TeamClusterer:
    """Stateful team-color clusterer with a warmup phase.

    Usage in demo.py:
        clusterer = TeamClusterer(warmup_frames=100)
        ...
        for each frame:
            dets = clusterer.process(frame, dets)   # adds 'team_id' to each det
    """
    def __init__(self, warmup_frames=100, n_teams=2):
        self.warmup_frames = warmup_frames
        self.n_teams = n_teams
        self._buffer = []        # list of (2,) float32 arrays during warmup
        self._frames_seen = 0
        self._kmeans = None      # fitted KMeans after warmup

    @property
    def is_ready(self):
        return self._kmeans is not None

    def process(self, frame_bgr, detections):
        """Add 'team_id' (int or None) to each detection in-place; return list.

        Detections whose pitch_xy is in the goal-area zone (within 5m of
        either goal line, i.e. X < 5 or X > 100) are EXCLUDED from the
        warmup buffer used to fit K-means. They are the most likely
        goalkeepers, whose anomalous jersey colors pull the cluster
        centers off the two outfield teams. They still get a team_id at
        prediction time -- we just don't let them poison the fit.
        """
        self._frames_seen += 1

        for det in detections:
            color = extract_jersey_color(frame_bgr, det['bbox'])
            if color is None:
                det['team_id'] = None
                continue

            if not self.is_ready:
                # Warmup: accumulate samples, but skip likely goalkeepers.
                pitch_xy = det.get('pitch_xy')
                is_likely_gk = (pitch_xy is not None and
                                (pitch_xy[0] < 5.0 or pitch_xy[0] > 100.0))
                if not is_likely_gk:
                    self._buffer.append(color)
                det['team_id'] = None
            else:
                # Post-warmup: predict for ALL detections (incl. likely GKs).
                det['team_id'] = self._predict(color)

        # End of warmup -> fit
        if not self.is_ready and self._frames_seen >= self.warmup_frames:
            self._fit()

        return detections

    def _fit(self):
        """Fit K-means on accumulated warmup colors."""
        if len(self._buffer) < self.n_teams:
            print(f"  [TeamClusterer] not enough samples ({len(self._buffer)}), skipping fit")
            return

        # TODO #2: stack buffer into (N, 2) array and fit KMeans.
        X = np.stack(self._buffer)
        self._kmeans = KMeans(n_clusters=self.n_teams, random_state=42, n_init=10).fit(X)
        centers = self._kmeans.cluster_centers_
        print(f"  [TeamClusterer] centers (H, S) = {centers.tolist()}")
        print(f"  [TeamClusterer] center distance = {np.linalg.norm(centers[0] - centers[1]):.2f}")
        print(f"  [TeamClusterer] fitted on {len(self._buffer)} samples", f"centers={self._kmeans.cluster_centers_}")
        pass

    def _predict(self, color):
        """Return team_id (int) for a single (2,) color."""
        # TODO #3: use self._kmeans.predict on a (1, 2) array, return int.
        return int(self._kmeans.predict(color.reshape(1, -1))[0])

if __name__ == "__main__":
    # smoke test with a synthetic frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[100:300, 200:400] = (50, 50, 200)   # a red "jersey"
    bbox = [200, 100, 400, 500]
    color = extract_jersey_color(frame, bbox)
    print("color =", color)
