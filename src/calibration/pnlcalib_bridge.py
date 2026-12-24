"""Bridge to PnLCalib calibration.

Loads PnLCalib's HRNet models and returns a ground-plane homography H per frame.

H maps PnLCalib's centered-origin pitch coords (X-52.5, Y-34) -> image (u, v).
Caller is responsible for the corner-origin <-> centered-origin offset.
"""
import sys
from pathlib import Path

PNLCALIB_PATH = Path(r"C:/Dev/SPORTS TECHNOLOGY/PnLCalib")
sys.path.insert(0, str(PNLCALIB_PATH))

import yaml
import torch
import numpy as np
import torchvision.transforms as T
import torchvision.transforms.functional as f
from PIL import Image
import cv2

from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib
from utils.utils_heatmap import (
    get_keypoints_from_heatmap_batch_maxpool,
    get_keypoints_from_heatmap_batch_maxpool_l,
    complete_keypoints,
    coords_to_dict,
)

KP_THRESHOLD = 0.3434
LINE_THRESHOLD = 0.7867

# Default for how many consecutive failed frames we keep reusing the last
# good H before giving up. At 25 fps, 30 ≈ 1.2 s of "blind extrapolation"
# -- enough to hide brief low-angle / replay shots without leaking obviously
# stale poses. Can be overridden per PnLCalibBridge instance for ablation.
MAX_PERSIST_FRAMES = 30

# EMA smoothing factor on H. None / 1.0 disables smoothing (use raw H).
# 0.3 keeps a 70/30 history/current mix, killing per-frame jitter on
# static-camera shots without lagging too much on slow pans.
# Default OFF — eval and the main SoccerNet demo path use raw H, so the
# reported 0.52 m metric stays exactly as published. Opt in per-clip via
# the --ema flag on demo.py when a particular video needs visual smoothing.
EMA_ALPHA_DEFAULT = None


class PnLCalibBridge:
    def __init__(self, device="cuda:0", max_persist_frames=MAX_PERSIST_FRAMES,
                 ema_alpha=EMA_ALPHA_DEFAULT):
        self.device = device
        self.max_persist_frames = max_persist_frames
        self.ema_alpha = ema_alpha
        self._last_good_H = None
        self._smoothed_H = None
        self._failure_streak = 0
        cfg = yaml.safe_load(open(PNLCALIB_PATH / "config/hrnetv2_w48.yaml"))
        cfg_l = yaml.safe_load(open(PNLCALIB_PATH / "config/hrnetv2_w48_l.yaml"))

        self.model = get_cls_net(cfg)
        self.model.load_state_dict(torch.load(PNLCALIB_PATH / "weights/SV_kp", map_location=device))
        self.model.to(device).eval()

        self.model_l = get_cls_net_l(cfg_l)
        self.model_l.load_state_dict(torch.load(PNLCALIB_PATH / "weights/SV_lines", map_location=device))
        self.model_l.to(device).eval()

        self.transform = T.Resize((540, 960))

    def _run_inference(self, frame_bgr):
        """Run PnLCalib inference, return 3x4 projection matrix P or None."""
        h_orig, w_orig = frame_bgr.shape[:2]
        cam = FramebyFrameCalib(iwidth=w_orig, iheight=h_orig, denormalize=True)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        x = f.to_tensor(Image.fromarray(rgb)).float().unsqueeze(0)
        x = x if x.size(-1) == 960 else self.transform(x)
        x = x.to(self.device)
        _, _, h, w = x.size()

        with torch.no_grad():
            heatmaps = self.model(x)
            heatmaps_l = self.model_l(x)

        kp = get_keypoints_from_heatmap_batch_maxpool(heatmaps[:, :-1])
        ln = get_keypoints_from_heatmap_batch_maxpool_l(heatmaps_l[:, :-1])
        kp_dict = coords_to_dict(kp, threshold=KP_THRESHOLD)
        ln_dict = coords_to_dict(ln, threshold=LINE_THRESHOLD)
        kp_dict, ln_dict = complete_keypoints(kp_dict[0], ln_dict[0], w=w, h=h, normalize=True)

        cam.update(kp_dict, ln_dict)
        params = cam.heuristic_voting(refine_lines=False)
        if params is None:
            return None

        cp = params["cam_params"]
        K = np.array([
            [cp['x_focal_length'], 0, cp['principal_point'][0]],
            [0, cp['y_focal_length'], cp['principal_point'][1]],
            [0, 0, 1]
        ])
        R = np.array(cp['rotation_matrix'])
        t = -np.array(cp['position_meters'])
        It = np.eye(4)[:-1]
        It[:, -1] = t
        P = K @ (R @ It)
        return P  # shape (3, 4)

    def _ema_smooth(self, H_raw):
        """Apply EMA on H after normalizing by H[2,2] (H is up-to-scale).

        Returns the smoothed H. Updates internal state.
        Skips smoothing if alpha is None / >= 1.0 or H[2,2] is degenerate.
        """
        if self.ema_alpha is None or self.ema_alpha >= 1.0:
            return H_raw
        if abs(H_raw[2, 2]) < 1e-8:
            return H_raw  # avoid blow-up from near-zero scale
        H_norm = H_raw / H_raw[2, 2]
        if self._smoothed_H is None:
            self._smoothed_H = H_norm.copy()
        else:
            self._smoothed_H = (
                self.ema_alpha * H_norm
                + (1.0 - self.ema_alpha) * self._smoothed_H
            )
        return self._smoothed_H.copy()

    def get_homography(self, frame_bgr, use_fallback=False):
        """Return 3x3 ground-plane homography H (centered-origin coords -> image),
        or None if calibration failed.

        Math reminder:
            P (3x4) maps (X, Y, Z, 1) -> image (u, v, 1).
            For Z=0 (ground plane), the Z column drops out, leaving a 3x3 H.
            H operates on (X_centered, Y_centered, 1) -> image (u, v, 1).

        use_fallback: if True, when current frame fails to calibrate but a
            previous frame succeeded within the last MAX_PERSIST_FRAMES,
            return that last good H instead of None. Hides brief calibration
            dropouts during replays / close-ups.

        When ema_alpha < 1.0, fresh successful inferences are EMA-smoothed
        before being cached / returned. Fallback paths reuse the last
        already-smoothed H untouched (no further decay on stale state).
        """
        P = self._run_inference(frame_bgr)
        if P is not None:
            H = P[:, [0, 1, 3]]
            # Validate before letting H touch the EMA accumulator or the
            # persistence cache. A single NaN here permanently poisons the
            # EMA (every future frame becomes alpha * good + (1-alpha) * NaN
            # = NaN) and the cached _last_good_H, which silently empties the
            # minimap for the rest of the clip.
            if np.all(np.isfinite(H)):
                H = self._ema_smooth(H)
                self._last_good_H = H
                self._failure_streak = 0
                return H

        self._failure_streak += 1
        if use_fallback and self._last_good_H is not None \
                and self._failure_streak <= self.max_persist_frames:
            return self._last_good_H
        return None


if __name__ == "__main__":
    # quick smoke test
    bridge = PnLCalibBridge(device="cuda:0")
    img = cv2.imread(str(PNLCALIB_PATH / "examples/messi_sample.png"))
    H = bridge.get_homography(img)
    print("H =\n", H)
    print("H shape:", None if H is None else H.shape)
