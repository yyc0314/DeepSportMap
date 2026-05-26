"""Project image-space player bboxes to pitch-space coordinates.

The pitch is 105m x 68m. We use corner-origin convention externally:
    (0, 0) = bottom-left corner of pitch
    (105, 68) = top-right corner
Internally we handle the offset to PnLCalib's centered-origin convention.
"""
import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


def bbox_to_foot_uv(bbox):
    """Get the (u, v) pixel coordinate of the bbox's foot midpoint.

    bbox: [x1, y1, x2, y2] in image pixels (top-left + bottom-right).
    Returns: (u, v) — bottom-center of the bbox.
    """
    # TODO: a player's "foot" in the image is roughly the bottom-center of
    # their bbox. Compute u (horizontal center) and v (bottom edge).
    u = (bbox[0] + bbox[2])/2 
    v = bbox[3]
    return u, v


def image_to_pitch(u, v, H_centered):
    """Map an image-space point (u, v) to pitch coordinates (X, Y) in meters,
    using corner-origin convention.

    H_centered: 3x3 homography from PnLCalibBridge.get_homography().
                It maps centered-origin (X_c, Y_c, 1) -> image (u, v, 1).

    Returns: (X, Y) in meters, corner-origin. None if mapping fails.
    """
    # Step 1: invert H so we go image -> pitch
    # TODO: use np.linalg.inv
    H_inv = np.linalg.inv(H_centered)

    # Step 2: apply H_inv to homogeneous (u, v, 1)
    # TODO: matrix-vector product, then divide by the last element to
    # normalize the homogeneous coordinate.
    p_homog = H_inv @ np.array([u, v, 1.0])
    Xc = p_homog[0] / p_homog[2]
    Yc = p_homog[1] / p_homog[2]

    # Step 3: convert centered-origin -> corner-origin
    # Centered origin is at the pitch center (52.5, 34) in corner coords.
    X = Xc + PITCH_LENGTH / 2
    Y = Yc + PITCH_WIDTH / 2

    return X, Y


def project_bboxes(detections, H_centered):
    """Convenience wrapper: take M2's output list of dicts and add 'pitch_xy'.

    detections: [{'track_id': int, 'bbox': [x1,y1,x2,y2], 'conf': float}, ...]
    H_centered: 3x3 from PnLCalibBridge.

    Returns: same list with each dict gaining 'pitch_xy': (X, Y) or None.
    """
    out = []
    for d in detections:
        u, v = bbox_to_foot_uv(d['bbox'])
        try:
            xy = image_to_pitch(u, v, H_centered)
        except Exception:
            xy = None
        out.append({**d, 'pitch_xy': xy})
    return out


if __name__ == "__main__":
    # quick smoke test with a synthetic H (identity-ish)
    H_test = np.eye(3)
    bbox = [100, 200, 150, 300]  # bottom-center: (125, 300)
    u, v = bbox_to_foot_uv(bbox)
    print(f"foot midpoint: ({u}, {v})")
    print(f"pitch xy: {image_to_pitch(u, v, H_test)}")
