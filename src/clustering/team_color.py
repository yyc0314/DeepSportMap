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
from sklearn.cluster import KMeans, DBSCAN


# BGR colors used to draw each team on the minimap.
TEAM_DRAW_COLORS = {
    0: (0, 0, 255),     # team 0 = red
    1: (255, 80, 0),    # team 1 = blue
    None: (180, 180, 180),  # unknown / warmup phase = gray
}


def extract_jersey_color(frame_bgr, bbox, color_space="hsv"):
    """Extract a single representative color from a player's jersey area.

    frame_bgr: HxWx3 uint8 BGR image (the broadcast frame)
    bbox:      [x1, y1, x2, y2] in image pixels
    color_space: "hsv" -> [H, S] (default; existing behavior)
                 "lab" -> [a*, b*] (Lab without L*, perceptually uniform
                                    chrominance space; lighting-invariant)

    Returns: numpy array shape (2,) with the median of the two informative
             channels, or None if the bbox is degenerate.

    Why drop the lighting channel (V for HSV, L for Lab):
        Stadium / broadcast lighting varies a lot frame-to-frame; the
        chrominance plane (H+S or a+b) is what actually identifies team
        colors. Lab is more perceptually uniform than HSV, so K-means
        Euclidean distance better matches human "color difference"
        judgment -- a potential advantage for similar-coloured teams.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]

    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    jersey_top = y1
    jersey_bot = y1 + int((y2 - y1) * 0.5)
    patch_bgr = frame_bgr[jersey_top:jersey_bot, x1:x2]

    if color_space == "lab":
        patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2Lab)
        a_median = np.median(patch_lab[:, :, 1])
        b_median = np.median(patch_lab[:, :, 2])
        return np.array([a_median, b_median], dtype=np.float32)

    # Default: HSV (H+S median)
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
    def __init__(self, warmup_frames=100, n_teams=2,
                 algorithm="kmeans", dbscan_eps=20.0, dbscan_min_samples=5,
                 color_space="hsv"):
        """algorithm: 'kmeans' (default) or 'dbscan'.
        color_space: 'hsv' (default) or 'lab' -- which chrominance plane
                     extract_jersey_color uses for samples.

        For 'dbscan':
          - Fit DBSCAN on warmup samples
          - Identify the 2 largest non-noise clusters as the two teams
          - Compute their centroids (mean of cluster members)
          - Predict subsequent samples by nearest centroid
          - Fall back to K-means if DBSCAN finds < 2 clusters
        dbscan_eps / dbscan_min_samples: see sklearn.cluster.DBSCAN.
        """
        self.warmup_frames = warmup_frames
        self.n_teams = n_teams
        self.algorithm = algorithm
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.color_space = color_space
        self._buffer = []          # list of (2,) float32 arrays during warmup
        self._frames_seen = 0
        self._kmeans = None        # fitted KMeans after warmup (kmeans mode)
        self._team_centers = None  # (n_teams, 2) centroids (dbscan mode)

    @property
    def is_ready(self):
        return self._kmeans is not None or self._team_centers is not None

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
            color = extract_jersey_color(frame_bgr, det['bbox'],
                                         color_space=self.color_space)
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
        """Fit clustering on accumulated warmup colors (kmeans or dbscan)."""
        if len(self._buffer) < self.n_teams:
            print(f"  [TeamClusterer] not enough samples ({len(self._buffer)}), skipping fit")
            return

        X = np.stack(self._buffer)

        if self.algorithm == "dbscan":
            self._fit_dbscan(X)
        else:
            self._fit_kmeans(X)

    def _fit_kmeans(self, X):
        self._kmeans = KMeans(n_clusters=self.n_teams, random_state=42, n_init=10).fit(X)
        centers = self._kmeans.cluster_centers_
        print(f"  [TeamClusterer:kmeans] centers (H, S) = {centers.tolist()}")
        print(f"  [TeamClusterer:kmeans] center distance = {np.linalg.norm(centers[0] - centers[1]):.2f}")
        print(f"  [TeamClusterer:kmeans] fitted on {len(self._buffer)} samples")

    def _fit_dbscan(self, X):
        """DBSCAN: density-based, no K specified, returns label -1 for noise.
        Take the n_teams largest non-noise clusters and use their centroids.
        Fall back to K-means if DBSCAN finds fewer than n_teams clusters."""
        db = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples).fit(X)
        labels = db.labels_
        unique = [l for l in set(labels) if l != -1]
        if len(unique) < self.n_teams:
            print(f"  [TeamClusterer:dbscan] only {len(unique)} cluster(s) found "
                  f"(noise={int((labels == -1).sum())}/{len(labels)}); "
                  f"falling back to KMeans")
            self._fit_kmeans(X)
            return

        sizes = sorted(((lbl, int((labels == lbl).sum())) for lbl in unique),
                       key=lambda kv: -kv[1])
        top = sizes[:self.n_teams]
        centers = np.stack([X[labels == lbl].mean(axis=0) for lbl, _ in top])
        self._team_centers = centers
        noise = int((labels == -1).sum())
        print(f"  [TeamClusterer:dbscan] {len(unique)} cluster(s) found, "
              f"sizes={dict(sizes)}, noise={noise}/{len(labels)}")
        print(f"  [TeamClusterer:dbscan] picked top {self.n_teams} cluster "
              f"sizes={[s for _, s in top]}")
        print(f"  [TeamClusterer:dbscan] centroids (H, S) = {centers.tolist()}")
        print(f"  [TeamClusterer:dbscan] centroid distance = {np.linalg.norm(centers[0] - centers[1]):.2f}")

    def _predict(self, color):
        """Return team_id (int) for a single (2,) color."""
        if self._team_centers is not None:
            # DBSCAN mode: nearest-centroid prediction.
            dists = np.linalg.norm(self._team_centers - color, axis=1)
            return int(np.argmin(dists))
        # K-means mode (default / fallback).
        return int(self._kmeans.predict(color.reshape(1, -1))[0])

if __name__ == "__main__":
    # smoke test with a synthetic frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[100:300, 200:400] = (50, 50, 200)   # a red "jersey"
    bbox = [200, 100, 400, 500]
    color = extract_jersey_color(frame, bbox)
    print("color =", color)
